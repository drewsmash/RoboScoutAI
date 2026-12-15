"""RoboScoutAI local web server."""

from __future__ import annotations

import os
import re
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.sessions import SessionMiddleware

from ramscout import __version__, managed
from ramscout import auth as site_auth
from ramscout.detect import TRACKER_MODES, list_strategies
from ramscout.gameconfig import new_season_plan, public_game
from ramscout import parallax_bridge
from ramscout.ingest import is_youtube_url, resolve_cookies_path
from ramscout.paths import is_frozen, jobs_dir, web_dir
from ramscout.picklist import (
    aggregate_cards,
    alliance_summary,
    compare_teams,
    suggest_picks,
)
from ramscout.suite_api import register_suite_routes
from ramscout.pipeline import (
    STORE,
    apply_assignments,
    apply_browser_tracks,
    apply_calibration,
    export_csv,
    start_job,
)
from ramscout.updater import (
    apply_update_now,
    check_for_update,
    git_branch,
    git_remote,
    github_repo,
    last_check,
    platform_key,
)

WEB = web_dir()
_UPLOAD_SUFFIXES = {".mp4", ".mkv", ".webm", ".mov", ".avi"}
_SAFE_UPLOAD_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_upload_name(filename: str | None, suffix: str) -> str:
    raw = Path(filename or f"upload{suffix}").name
    cleaned = _SAFE_UPLOAD_NAME.sub("_", raw).strip("._") or f"upload{suffix}"
    if not Path(cleaned).suffix:
        cleaned = f"{cleaned}{suffix}"
    return cleaned


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        site_auth.bootstrap_admin()
    except Exception:  # noqa: BLE001
        pass

    def worker() -> None:
        try:
            if managed.is_managed():
                managed.check_for_update()
            else:
                check_for_update()
        except Exception:  # noqa: BLE001
            pass
        try:
            from ramscout.detect import ensure_detector_weights

            ensure_detector_weights()
        except Exception:  # noqa: BLE001
            pass

    threading.Thread(target=worker, daemon=True).start()
    yield


app = FastAPI(title="RoboScoutAI", version=__version__, lifespan=lifespan)
register_suite_routes(app)


@app.middleware("http")
async def auth_gate(request: Request, call_next):
    if not site_auth.auth_enabled():
        return await call_next(request)
    path = request.url.path
    if site_auth.path_is_public(path):
        return await call_next(request)
    user = site_auth.session_user(request)
    if user:
        return await call_next(request)
    if path.startswith("/api/"):
        return JSONResponse({"detail": "sign in required"}, status_code=401)
    nxt = path if path.startswith("/") else "/app"
    return RedirectResponse(url=f"/login?next={nxt}", status_code=303)


# Session must wrap auth_gate (add last → outermost) so request.session exists.
app.add_middleware(
    SessionMiddleware,
    secret_key=site_auth.session_secret(),
    session_cookie="roboscout_session",
    same_site="lax",
    https_only=False,
    max_age=60 * 60 * 24 * 14,
)

app.mount("/static", StaticFiles(directory=WEB), name="static")


class AuthLoginRequest(BaseModel):
    email: str
    password: str


class AuthRegisterRequest(BaseModel):
    email: str
    password: str
    name: str = ""
    invite_code: str = ""


class StartRequest(BaseModel):
    url: str = ""
    tba_key: str = ""
    event_key: str = ""
    match_key: str = ""
    demo: bool = False
    crop_top: float = 0.10
    crop_bottom: float = 0.65
    tracker_mode: str = "auto"
    openai_key: str = ""
    google_key: str = ""
    ai_gateway_key: str = ""
    auto_multicam: bool = True
    top_overview_only: bool = True
    crop_locked: bool = False
    use_local_scout: bool = True



class CalibrateRequest(BaseModel):
    src_points: list[list[float]] = Field(min_length=4, max_length=4)


class AssignRequest(BaseModel):
    assignments: dict[str, str]


class BrowserTracksRequest(BaseModel):
    """Pixel-space feet from the browser potato tracker (no AI)."""

    samples: list[dict] = Field(default_factory=list)
    replace: bool = False


class PicklistRequest(BaseModel):
    cards: list[dict] = Field(default_factory=list)
    already_picked: list[int] = Field(default_factory=list)
    limit: int = 24


class CompareRequest(BaseModel):
    cards: list[dict] = Field(default_factory=list)
    teams: list[int] = Field(default_factory=list)


@app.get("/")
def landing(request: Request):
    """Marketing site home. Signed-in users go straight to the studio."""
    if site_auth.auth_enabled() and site_auth.session_user(request):
        return RedirectResponse(url="/app", status_code=303)
    if not site_auth.auth_enabled():
        # Desktop / local: keep the studio as the default surface.
        return FileResponse(WEB / "index.html")
    return FileResponse(WEB / "landing.html")


@app.get("/login")
def login_page(request: Request):
    if not site_auth.auth_enabled():
        return RedirectResponse(url="/app", status_code=303)
    if site_auth.session_user(request):
        return RedirectResponse(url="/app", status_code=303)
    return FileResponse(WEB / "login.html")


@app.get("/app")
def studio_app(request: Request):
    if site_auth.auth_enabled() and not site_auth.session_user(request):
        return RedirectResponse(url="/login?next=/app", status_code=303)
    return FileResponse(WEB / "index.html")


@app.get("/api/auth/status")
def auth_status(request: Request) -> dict:
    user = site_auth.session_user(request)
    st = site_auth.status()
    return {
        **st,
        "signed_in": bool(user),
        "user": user,
    }


@app.post("/api/auth/login")
def auth_login(body: AuthLoginRequest, request: Request) -> dict:
    if not site_auth.auth_enabled():
        return {"ok": True, "auth_disabled": True, "user": None}
    user = site_auth.authenticate(body.email, body.password)
    if not user:
        raise HTTPException(status_code=401, detail="invalid email or password")
    request.session["user"] = user
    return {"ok": True, "user": user}


@app.post("/api/auth/logout")
def auth_logout(request: Request) -> dict:
    request.session.clear()
    return {"ok": True}


@app.post("/api/auth/register")
def auth_register(body: AuthRegisterRequest, request: Request) -> dict:
    if not site_auth.auth_enabled():
        raise HTTPException(status_code=400, detail="auth disabled")
    if not site_auth.registration_open():
        raise HTTPException(status_code=403, detail="registration closed — ask an admin")
    invite = (os.environ.get("ROBOSCOUT_INVITE_CODE") or "").strip()
    # Invite is enforced only when open registration is off.
    if invite and not site_auth.allow_open_register() and body.invite_code.strip() != invite:
        raise HTTPException(status_code=403, detail="invalid invite code")
    try:
        user = site_auth.create_user(body.email, body.password, name=body.name, role="member")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    request.session["user"] = user
    return {"ok": True, "user": user}


@app.get("/api/health")
def health() -> dict:
    from ramscout.deps import check_deps

    deps = check_deps()
    parallax = parallax_bridge.status()
    return {
        "status": "ok" if deps.get("ok") else "degraded",
        "version": __version__,
        "deps_ok": bool(deps.get("ok")),
        "missing_required": list(deps.get("missing_required") or []),
        "missing_optional": list(deps.get("missing_optional") or []),
        "install": list(deps.get("install") or []),
        "detector": deps.get("detector") or {},
        "notes": list(deps.get("notes") or []),
        "scout_model": _scout_model_status(),
        "parallax": {
            "available": parallax.get("available"),
            "running": parallax.get("running"),
            "weights_ready": parallax.get("weights_ready"),
            "weights_total": parallax.get("weights_total"),
            "ui_url": parallax.get("ui_url"),
            "upstream_sha": parallax.get("upstream_sha"),
        },
        "auth": site_auth.status(),
    }


@app.get("/api/version")
def version() -> dict:
    is_managed = managed.is_managed()
    cached = managed.last_check() if is_managed else last_check()
    cookies = resolve_cookies_path()
    return {
        "version": __version__,
        "frozen": is_frozen(),
        "platform": platform_key(),
        "repo": github_repo(),
        "git_remote": git_remote(),
        "git_branch": (managed.update_channel() or git_branch()) if is_managed else git_branch(),
        "managed": is_managed,
        "manager": managed.info(),
        "update": cached,
        "cookies": {
            "found": cookies is not None,
            "path": str(cookies) if cookies else None,
        },
    }


@app.get("/api/updates/check")
def updates_check() -> dict:
    if managed.is_managed():
        return managed.check_for_update()
    return check_for_update().as_dict()


@app.get("/api/updates/status")
def updates_status() -> dict:
    """Progress of a manager-driven update (side-by-side download/verify/install)."""
    return managed.status()


@app.post("/api/updates/relaunch")
def updates_relaunch() -> dict:
    """Ask the manager to restart us on the freshly installed version."""
    result = managed.request_relaunch()
    if not result.get("ok"):
        raise HTTPException(status_code=400, detail=result.get("message") or "not managed")
    return result


@app.post("/api/updates/download")
def updates_download() -> dict:
    """Fetch and apply an update: via the manager when managed, else the git updater."""
    if managed.is_managed():
        return managed.start_update()
    try:
        result = apply_update_now()
    except Exception as exc:  # noqa: BLE001
        # Last-resort manual fallback only — prefer newest release, never auto-open on success.
        from ramscout.updater import manual_download_url

        return {
            "ok": False,
            "open_url": manual_download_url(),
            "message": (
                f"Git update failed ({exc}). "
                "Open the newest RoboScoutAI-windows-x64.exe from Releases (or the local "
                "update-cache) and run it — More info → Run anyway if SmartScreen blocks."
            ),
            "error": str(exc),
            "restarting": False,
        }
    # Successful git apply must never include open_url (UI would browser-download).
    if result.get("ok"):
        result.pop("open_url", None)
        return result
    update = result.get("update") or {}
    if not result.get("open_url"):
        # Prefer a versioned/latest Releases link over a bare git browse URL.
        from ramscout.updater import manual_download_url

        latest = ""
        if isinstance(update, dict):
            latest = str(update.get("latest_version") or "")
        asset = ""
        if isinstance(update, dict):
            asset = str(update.get("asset_name") or "")
            if asset.startswith("git:"):
                asset = ""
        result["open_url"] = manual_download_url(version=latest, asset_name=asset)
    return result


@app.get("/api/game")
def game_config(year: int | None = None) -> dict:
    return public_game(year)


@app.get("/api/game/new-season")
def game_new_season(year: int = 2027) -> dict:
    """Checklist for standing up a new FRC game year (RoboScoutAI + Parallax)."""
    return new_season_plan(year)


@app.get("/api/parallax/status")
def parallax_status() -> dict:
    return parallax_bridge.status()


@app.get("/api/gpu/rental")
def gpu_rental_status() -> dict:
    """How to rent a cloud GPU (RunPod / vast.ai) — keys stay local; CLI rents."""
    from ramscout.gpu_rent import status as gpu_status

    return gpu_status()


@app.post("/api/parallax/start")
def parallax_start() -> dict:
    result = parallax_bridge.start()
    if not result.get("ok"):
        raise HTTPException(status_code=500, detail=result.get("error") or "start failed")
    return result


@app.post("/api/parallax/stop")
def parallax_stop() -> dict:
    return parallax_bridge.stop()


@app.get("/api/parallax/seasons")
def parallax_seasons() -> dict:
    return {"seasons": parallax_bridge.seasons_summary(), "checklist": parallax_bridge.new_game_checklist()}


class VisionImportRequest(BaseModel):
    """Parallax metric envelope or whole-event scouting export."""

    payload: dict = Field(default_factory=dict)
    replace_event: bool = False


class VisionImportEventRequest(BaseModel):
    """Pull a finished event export from the running Vision service."""

    event_key: str = Field(..., min_length=1, max_length=64)
    replace_event: bool = True


@app.post("/api/parallax/import")
def parallax_import(body: VisionImportRequest) -> dict:
    """Merge RoboScout Vision / Parallax scouting JSON into the Scoutbook."""
    from ramscout.parallax_import import import_vision_payload

    payload = body.payload or {}
    if not payload:
        raise HTTPException(status_code=400, detail="payload required")
    try:
        return import_vision_payload(payload, replace_event=body.replace_event)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/parallax/import-event")
def parallax_import_event(body: VisionImportEventRequest) -> dict:
    """Fetch Vision ``/api/scouting/{event}/export`` and merge into Scoutbook."""
    from ramscout.parallax_import import import_vision_payload
    from ramscout.scoutbook import load_scout_book

    fetched = parallax_bridge.fetch_scouting_export(body.event_key)
    if not fetched.get("ok"):
        raise HTTPException(
            status_code=502,
            detail=fetched.get("error") or "Vision export failed — is RoboScout Vision running?",
        )
    try:
        result = import_vision_payload(fetched["payload"], replace_event=body.replace_event)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    book = load_scout_book()
    result["scoutbook"] = {
        "matches": book.get("matches") or [],
        "cards": book.get("cards") or [],
        "play_by_play": book.get("play_by_play") or [],
        "notes": book.get("notes") or {},
        "watchlist": book.get("watchlist") or [],
    }
    result["source_url"] = fetched.get("url")
    return result


@app.get("/api/trackers")
def trackers() -> dict:
    """List tracking modes and which strategies are available on this machine."""
    strategies = list_strategies()
    avail = {row["name"]: bool(row["available"]) for row in strategies}
    modes = []
    for key, meta in TRACKER_MODES.items():
        wanted = list(meta["strategies"])
        missing = [s for s in wanted if not avail.get(s, False)]
        special = [s for s in wanted if s in {"yolo", "openai", "gemini"}]
        # "Full" when every special strategy the mode asks for is present;
        # potato strategies are always available so a mode never fully fails.
        status = "full" if not missing else ("partial" if len(missing) < len(special) or not special else "fallback")
        modes.append(
            {
                "id": key,
                "label": meta["label"],
                "description": meta["description"],
                "strategies": wanted,
                "missing": missing,
                "status": status,
                "default": key == "auto",
                "benchmark": bool(meta.get("benchmark")),
            }
        )
    try:
        from ramscout.depth import depth_backends

        depth = depth_backends()
    except Exception as exc:  # noqa: BLE001
        depth = {"error": str(exc)}
    try:
        from ramscout.onnx_detector import detector_status

        detector = detector_status()
    except Exception as exc:  # noqa: BLE001
        detector = {"error": str(exc), "frc_ready": False}
    try:
        from ramscout.deps import check_deps

        deps = check_deps()
    except Exception as exc:  # noqa: BLE001
        deps = {"ok": False, "error": str(exc)}
    return {
        "modes": modes,
        "strategies": strategies,
        "depth": depth,
        "detector": detector,
        "deps": {
            "ok": bool(deps.get("ok")),
            "missing_required": list(deps.get("missing_required") or []),
            "missing_optional": list(deps.get("missing_optional") or []),
            "install": list(deps.get("install") or []),
            "required": deps.get("required") or [],
            "optional": deps.get("optional") or [],
        },
        "scout_model": _scout_model_status(),
        "env_hints": {
            "openai": "OPENAI_API_KEY",
            "google": "GOOGLE_API_KEY or GEMINI_API_KEY",
            "yolo": "pip install ultralytics (+ optional models/*.pt) — training only; runtime prefers ONNX",
            "onnx": "pip install onnxruntime (+ models/robot.onnx) — packaged local detector",
            "install": "pip install -r requirements.txt && python -m ramscout.deps --strict",
            "jev": "AI_GATEWAY_API_KEY (Vercel AI Gateway → typesafe-ai/jev)",
        },
    }


def _normalize_crop(crop_top: float, crop_bottom: float) -> tuple[float, float]:
    """Normalize overview crop. Bottom may be < 0.5 for a tight top widescreen lock."""
    if crop_bottom <= crop_top:
        raise HTTPException(400, "Crop bottom must be below crop top.")
    top = min(max(crop_top, 0.0), 0.45)
    bottom = min(max(crop_bottom, 0.25), 1.0)
    if bottom <= top:
        raise HTTPException(400, "Crop bottom must be below crop top.")
    return top, bottom


@app.post("/api/jobs")
def create_job(body: StartRequest) -> dict:
    if body.demo:
        sent = getattr(body, "model_fields_set", None) or getattr(body, "__fields_set__", set())
        job = start_job(
            url=body.url or "demo://sample",
            demo=True,
            tba_key=body.tba_key,
            event_key=body.event_key.strip(),
            match_key=body.match_key.strip(),
            crop_top=body.crop_top if "crop_top" in sent else 0.02,
            crop_bottom=body.crop_bottom if "crop_bottom" in sent else 0.58,
            tracker_mode=body.tracker_mode.strip() or "auto",
            openai_key=body.openai_key.strip(),
            google_key=body.google_key.strip(),
            ai_gateway_key=body.ai_gateway_key.strip(),
            auto_multicam=bool(body.auto_multicam),
            top_overview_only=bool(body.top_overview_only),
            crop_locked=bool(body.crop_locked),
            use_local_scout=bool(body.use_local_scout),
        )
        return job.public()
    if not body.url.strip():
        raise HTTPException(400, "Paste a YouTube match video URL or upload a local file.")
    top, bottom = _normalize_crop(body.crop_top, body.crop_bottom)
    job = start_job(
        url=body.url.strip(),
        tba_key=body.tba_key.strip() or os.environ.get("TBA_AUTH_KEY", ""),
        event_key=body.event_key.strip(),
        match_key=body.match_key.strip(),
        crop_top=top,
        crop_bottom=bottom,
        tracker_mode=body.tracker_mode.strip() or "auto",
        openai_key=body.openai_key.strip() or os.environ.get("OPENAI_API_KEY", ""),
        google_key=body.google_key.strip()
        or os.environ.get("GOOGLE_API_KEY", "")
        or os.environ.get("GEMINI_API_KEY", ""),
        ai_gateway_key=body.ai_gateway_key.strip()
        or os.environ.get("AI_GATEWAY_API_KEY", "")
        or os.environ.get("VERCEL_AI_GATEWAY_API_KEY", ""),
        auto_multicam=bool(body.auto_multicam),
        top_overview_only=bool(body.top_overview_only),
        crop_locked=bool(body.crop_locked),
        use_local_scout=bool(body.use_local_scout),
    )
    return job.public()


@app.post("/api/jobs/upload")
async def create_job_upload(
    file: UploadFile = File(...),
    url: str = Form(""),
    tba_key: str = Form(""),
    event_key: str = Form(""),
    match_key: str = Form(""),
    crop_top: float = Form(0.10),
    crop_bottom: float = Form(0.65),
    tracker_mode: str = Form("auto"),
    openai_key: str = Form(""),
    google_key: str = Form(""),
    ai_gateway_key: str = Form(""),
    auto_multicam: bool = Form(True),
    top_overview_only: bool = Form(True),
    crop_locked: bool = Form(False),
    use_local_scout: bool = Form(True),
) -> dict:
    """Analyze an already-downloaded match VOD (bypasses YouTube bot checks)."""
    suffix = Path(file.filename or "upload.mp4").suffix.lower() or ".mp4"
    if suffix not in _UPLOAD_SUFFIXES:
        raise HTTPException(400, "Upload an mp4/mkv/webm/mov match video.")
    top, bottom = _normalize_crop(crop_top, crop_bottom)

    staging = jobs_dir() / "_uploads"
    staging.mkdir(parents=True, exist_ok=True)
    safe_name = _safe_upload_name(file.filename, suffix)
    tmp_path = staging / f"{uuid.uuid4().hex}_{safe_name}"
    size = 0
    try:
        with tmp_path.open("wb") as fh:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                fh.write(chunk)
        if size < 1024:
            raise HTTPException(
                400,
                "Uploaded file is empty or too small. Choose a real MP4/MKV match VOD.",
            )
        yt_url = (url or "").strip()
        # Prefer YouTube URL only for metadata; local file is the media source.
        meta_url = yt_url if is_youtube_url(yt_url) else str(tmp_path.resolve())
        job = start_job(
            url=meta_url,
            tba_key=(tba_key or "").strip() or os.environ.get("TBA_AUTH_KEY", ""),
            event_key=(event_key or "").strip(),
            match_key=(match_key or "").strip(),
            crop_top=top,
            crop_bottom=bottom,
            local_video=tmp_path,
            tracker_mode=(tracker_mode or "auto").strip() or "auto",
            openai_key=(openai_key or "").strip() or os.environ.get("OPENAI_API_KEY", ""),
            google_key=(google_key or "").strip()
            or os.environ.get("GOOGLE_API_KEY", "")
            or os.environ.get("GEMINI_API_KEY", ""),
            ai_gateway_key=(ai_gateway_key or "").strip()
            or os.environ.get("AI_GATEWAY_API_KEY", "")
            or os.environ.get("VERCEL_AI_GATEWAY_API_KEY", ""),
            auto_multicam=bool(auto_multicam),
            top_overview_only=bool(top_overview_only),
            crop_locked=bool(crop_locked),
            use_local_scout=bool(use_local_scout),
        )
    except HTTPException:
        tmp_path.unlink(missing_ok=True)
        raise
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    else:
        # start_job copies into the job folder synchronously; staging file can go.
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
    return job.public()


def _scout_model_status() -> dict:
    try:
        from ramscout.laya import scout_model_status

        return scout_model_status()
    except Exception as exc:  # noqa: BLE001
        return {
            "name": "local scout model",
            "installed": False,
            "state": "not installed",
            "install_command": "pip install -r requirements-laya.txt",
            "error": str(exc),
        }


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    job = STORE.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job.")
    if job.status in {"ready", "error", "cancelled"}:
        return job.public()
    STORE.update(job, cancel_requested=True, message="Cancelling…")
    return job.public()


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = STORE.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job.")
    return job.public()


@app.post("/api/jobs/{job_id}/calibrate")
def calibrate(job_id: str, body: CalibrateRequest) -> dict:
    job = STORE.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job.")
    return apply_calibration(job, body.src_points).public()


@app.post("/api/jobs/{job_id}/assign")
def assign(job_id: str, body: AssignRequest) -> dict:
    job = STORE.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job.")
    return apply_assignments(job, body.assignments).public()


@app.post("/api/jobs/{job_id}/browser-tracks")
def browser_tracks(job_id: str, body: BrowserTracksRequest) -> dict:
    """Ingest dumb browser frame-diff tracks (potato fallback, no models)."""
    job = STORE.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job.")
    if job.status not in {"ready", "tracking", "scouting"}:
        raise HTTPException(400, "Job is not ready for browser tracks yet.")
    return apply_browser_tracks(job, body.samples, replace=body.replace).public()


@app.get("/api/jobs/{job_id}/export.json")
def export_json(job_id: str) -> dict:
    job = STORE.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job.")
    return job.public()


@app.get("/api/jobs/{job_id}/export.csv")
def export_csv_file(job_id: str) -> PlainTextResponse:
    job = STORE.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job.")
    return PlainTextResponse(export_csv(job), media_type="text/csv")


@app.get("/api/jobs/{job_id}/video")
def job_video(job_id: str) -> FileResponse:
    job = STORE.get(job_id)
    if job is None or not job.video_path:
        raise HTTPException(404, "No video for this job.")
    return FileResponse(job.video_path)


@app.get("/api/jobs/{job_id}/frame")
def job_frame(job_id: str) -> FileResponse:
    job = STORE.get(job_id)
    if job is None or not job.frame_path:
        raise HTTPException(404, "No calibration frame for this job.")
    return FileResponse(job.frame_path)


@app.post("/api/picklist")
def picklist(body: PicklistRequest) -> dict:
    cards = aggregate_cards(body.cards) if body.cards else []
    return suggest_picks(cards, already_picked=body.already_picked, limit=body.limit)


@app.post("/api/compare")
def compare(body: CompareRequest) -> dict:
    if not body.teams:
        raise HTTPException(400, "Provide at least one team number.")
    cards = aggregate_cards(body.cards) if body.cards else []
    return {
        "compare": compare_teams(cards, body.teams),
        "alliance": alliance_summary(cards, body.teams[:3]),
    }


@app.get("/api/jobs/{job_id}/picklist")
def job_picklist(job_id: str, limit: int = 12) -> dict:
    job = STORE.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job.")
    return suggest_picks(job.cards or [], limit=limit)


if __name__ == "__main__":
    from desktop.main import main

    raise SystemExit(main())
