"""Website session auth for RoboScoutAI (self-hosted Docker / multi-user).

Desktop / local source installs keep ``ROBOSCOUT_AUTH_MODE=off`` (default).
Website / Docker sets ``ROBOSCOUT_AUTH_MODE=on`` and bootstraps an admin from
``ROBOSCOUT_ADMIN_EMAIL`` + ``ROBOSCOUT_ADMIN_PASSWORD``.

Passwords are PBKDF2-SHA256; sessions are Starlette signed cookies.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ramscout.paths import data_dir

_LOCK = threading.Lock()
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

PUBLIC_API_PREFIXES = (
    "/api/auth/",
    "/api/health",
    "/api/version",
)
PUBLIC_PATHS = {
    "/",
    "/login",
    "/favicon.ico",
    "/favicon.svg",
    "/favicon.png",
}


def auth_enabled() -> bool:
    mode = (os.environ.get("ROBOSCOUT_AUTH_MODE") or "off").strip().lower()
    return mode in {"on", "1", "true", "yes", "required", "website"}


def session_secret() -> str:
    secret = (os.environ.get("ROBOSCOUT_SESSION_SECRET") or "").strip()
    if secret:
        return secret
    # Stable-enough fallback for local/dev so restarts don't always log everyone out.
    # Production website MUST set ROBOSCOUT_SESSION_SECRET.
    path = data_dir() / ".session_secret"
    with _LOCK:
        if path.is_file():
            return path.read_text(encoding="utf-8").strip()
        value = secrets.token_urlsafe(48)
        path.write_text(value, encoding="utf-8")
        return value


def _users_path() -> Path:
    return data_dir() / "auth_users.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _hash_password(password: str, *, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return f"pbkdf2_sha256$200000${salt.hex()}${digest.hex()}"


def _verify_password(password: str, encoded: str) -> bool:
    try:
        algo, rounds_s, salt_hex, digest_hex = encoded.split("$", 3)
    except ValueError:
        return False
    if algo != "pbkdf2_sha256":
        return False
    try:
        rounds = int(rounds_s)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
    except ValueError:
        return False
    got = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, rounds)
    return hmac.compare_digest(got, expected)


def load_users() -> dict[str, Any]:
    path = _users_path()
    with _LOCK:
        if not path.is_file():
            return {"users": []}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"users": []}
    if not isinstance(data, dict):
        return {"users": []}
    data.setdefault("users", [])
    return data


def save_users(data: dict[str, Any]) -> None:
    path = _users_path()
    with _LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(path)


def public_user(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row.get("id"),
        "email": row.get("email"),
        "name": row.get("name") or row.get("email"),
        "role": row.get("role") or "member",
    }


def find_user(email: str) -> dict[str, Any] | None:
    needle = email.strip().lower()
    for row in load_users().get("users") or []:
        if str(row.get("email") or "").lower() == needle:
            return row
    return None


def authenticate(email: str, password: str) -> dict[str, Any] | None:
    row = find_user(email)
    if not row:
        return None
    if not _verify_password(password, str(row.get("password_hash") or "")):
        return None
    return public_user(row)


def create_user(
    email: str,
    password: str,
    *,
    name: str = "",
    role: str = "member",
) -> dict[str, Any]:
    email = email.strip().lower()
    if not _EMAIL_RE.match(email):
        raise ValueError("invalid email")
    if len(password) < 8:
        raise ValueError("password must be at least 8 characters")
    data = load_users()
    if any(str(u.get("email") or "").lower() == email for u in data["users"]):
        raise ValueError("email already registered")
    row = {
        "id": secrets.token_hex(8),
        "email": email,
        "name": (name or email.split("@")[0]).strip(),
        "role": role if role in {"admin", "member"} else "member",
        "password_hash": _hash_password(password),
        "created_at": _now(),
    }
    data["users"].append(row)
    save_users(data)
    return public_user(row)


def bootstrap_admin() -> dict[str, Any] | None:
    """Create the first admin from env when the users file is empty."""
    if load_users().get("users"):
        return None
    email = (os.environ.get("ROBOSCOUT_ADMIN_EMAIL") or "").strip()
    password = (os.environ.get("ROBOSCOUT_ADMIN_PASSWORD") or "").strip()
    name = (os.environ.get("ROBOSCOUT_ADMIN_NAME") or "Admin").strip()
    if not email or not password:
        return None
    return create_user(email, password, name=name, role="admin")


def path_is_public(path: str) -> bool:
    if path in PUBLIC_PATHS:
        return True
    if path.startswith("/static/"):
        return True
    for prefix in PUBLIC_API_PREFIXES:
        if path == prefix.rstrip("/") or path.startswith(prefix):
            return True
    return False


def session_user(request) -> dict[str, Any] | None:
    user = request.session.get("user")
    return user if isinstance(user, dict) and user.get("email") else None


def require_user(request) -> dict[str, Any]:
    user = session_user(request)
    if not user:
        from fastapi import HTTPException

        raise HTTPException(status_code=401, detail="sign in required")
    return user


def allow_open_register() -> bool:
    return (os.environ.get("ROBOSCOUT_ALLOW_REGISTER") or "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def invite_code_configured() -> bool:
    return bool((os.environ.get("ROBOSCOUT_INVITE_CODE") or "").strip())


def registration_open() -> bool:
    """True when visitors can create an account (open register or invite code)."""
    return allow_open_register() or invite_code_configured()


def status() -> dict[str, Any]:
    users = load_users().get("users") or []
    return {
        "enabled": auth_enabled(),
        "user_count": len(users),
        "admin_bootstrapped": any(u.get("role") == "admin" for u in users),
        "has_session_secret_env": bool((os.environ.get("ROBOSCOUT_SESSION_SECRET") or "").strip()),
        "allow_register": allow_open_register(),
        "invite_required": invite_code_configured() and not allow_open_register(),
        "registration_open": registration_open(),
        "login_url": "/login",
        "app_url": "/app",
    }
