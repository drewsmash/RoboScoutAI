"""Side-by-side before/after reel: title cards + paired replays of the SAME
match video (e.g. default vs widened bumper-colour windows), each half an
x-ray render from scripts/demo_reel.py.

    .venv/bin/python scripts/compare_reel.py spec.json [--jobs N]

Spec (JSON)::

    {"out": "data/demo_reel/bumpers.mp4", "fps": 30,
     "segments": [
       {"type": "card", "title": "...", "subtitle": "...", "seconds": 5},
       {"type": "pair", "start": 0, "end": null, "xray": true,
        "card": {"title": "...", "subtitle": "...", "seconds": 3},
        "left":  {"replay_id": "...", "label": "BEFORE: default colours",
                  "lines": ["4322 tracked on RED (wrong) ...", "..."]},
        "right": {"replay_id": "...", "label": "AFTER: widened blue",
                  "lines": ["..."]}}]}

How: an intermediate demo_reel spec (cards + one match segment per pair side,
no per-segment card) is rendered with demo_reel (its part cache and x-ray
cache apply), then each pair's two parts are composed with ffmpeg on a
1920x1080 canvas: label strip, both MAIN views (demo_reel frame rows 0-723)
at 952 px wide, each side's FIELD MAP panel (x 0-615, rows 724-1079) below,
and the per-side text lines at the bottom (corner-camera panels dropped). The
two sides are synced by source frame: the left clip is trimmed so it starts
at the right replay's first source frame (and vice versa), then both are cut
to the shorter length. Pair cards are rendered as normal demo_reel cards.
Everything is concatenated with a re-encode (H.264 CRF 18, silent AAC).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
MAIN_H = 724          # demo_reel composition: main view rows
MAP_W, MAP_Y = 616, 724
LEG_X, LEG_Y, LEG_W, LEG_H = 960, 732, 960, 28   # x-ray legend in the title strip


def _replay_meta(rid: str) -> dict:
    return json.loads((REPO / "web/replays" / rid / "meta.json").read_text())


def _first_source_frame_and_fps(rid: str):
    fr = _replay_meta(rid)["frames"]
    # source fps from the frame_num/t slope
    a, b = fr[0], fr[-1]
    fps = (b["frame_num"] - a["frame_num"]) / max(1e-6, b["t"] - a["t"])
    return a["frame_num"], fps


def build_demo_spec(spec: dict, parts_out: Path):
    """demo_reel spec + index map: list of (kind, seg_index or (left, right))."""
    segs, plan = [], []
    for s in spec["segments"]:
        if s["type"] == "card":
            plan.append(("card", len(segs)))
            segs.append(s)
        elif s["type"] == "pair":
            if s.get("card"):
                c = dict(s["card"], type="card")
                plan.append(("card", len(segs)))
                segs.append(c)
            idx = []
            for side in ("left", "right"):
                seg = {"type": "match", "replay_id": s[side]["replay_id"],
                       "xray": bool(s.get("xray", True)), "start": s.get("start", 0)}
                if s.get("end") is not None:
                    seg["end"] = s["end"]
                idx.append(len(segs))
                segs.append(seg)
            plan.append(("pair", tuple(idx), s))
        else:
            raise SystemExit(f"unknown segment type {s['type']}")
    demo = {k: v for k, v in spec.items() if k not in ("segments", "out")}
    demo["out"] = str(parts_out)
    demo["segments"] = segs
    return demo, plan


def part_for(parts_dir: Path, si: int, kind: str) -> Path:
    c = sorted(parts_dir.glob(f"seg{si:03d}_{kind}_f_*.mp4"), key=lambda p: p.stat().st_mtime)
    if not c:
        raise SystemExit(f"no rendered part for segment {si} ({kind}) in {parts_dir}")
    return c[-1]


def _esc(t: str) -> str:
    return (t.replace("\\", "\\\\").replace(":", "\\:").replace("'", "’")
             .replace(",", "\\,"))


def compose_pair(left: Path, right: Path, seg: dict, out: Path, fps: int, tmp: Path) -> None:
    lrid, rrid = seg["left"]["replay_id"], seg["right"]["replay_id"]
    lf0, lfps = _first_source_frame_and_fps(lrid)
    rf0, rfps = _first_source_frame_and_fps(rrid)
    # replay time 0 = first source frame; align both on the later start.
    lskip = max(0.0, (rf0 - lf0) / lfps)
    rskip = max(0.0, (lf0 - rf0) / rfps)

    def dur(p):
        return float(subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)]).strip())
    length = min(dur(left) - lskip, dur(right) - rskip)
    if abs(lskip) + abs(rskip) > 0:
        print(f"  sync: left skip {lskip:.2f} s, right skip {rskip:.2f} s", flush=True)

    W, H = 1920, 1080
    mw = 952
    mh = round(MAIN_H * mw / 1920 / 2) * 2          # 358
    mapw = 640
    maph = round((H - MAP_Y) * mapw / MAP_W / 2) * 2   # 370
    top = 70
    legend = bool(seg.get("xray", True))
    leg_y = top + mh + 4
    map_y = top + mh + (44 if legend else 14)
    text_y = map_y + maph + 12
    f = []
    for i, (src, skip) in enumerate(((0, lskip), (1, rskip))):
        f.append(f"[{src}:v]trim=start={skip:.3f}:duration={length:.3f},setpts=PTS-STARTPTS,split=3[m{i}][f{i}][l{i}]")
        f.append(f"[m{i}]crop=1920:{MAIN_H}:0:0,scale={mw}:{mh}[mv{i}]")
        f.append(f"[f{i}]crop={MAP_W}:{H - MAP_Y}:0:{MAP_Y},scale={mapw}:{maph}[fm{i}]")
        # x-ray legend (live layer counts) from the dashboard title strip
        f.append(f"[l{i}]crop={LEG_W}:{LEG_H}:{LEG_X}:{LEG_Y},scale={mw}:-2[lg{i}]")
    f.append(f"color=c=0x101114:s={W}x{H}:r={fps}:d={length:.3f}[bg]")
    f.append(f"[bg][mv0]overlay=x=5:y={top}[a]")
    f.append(f"[a][mv1]overlay=x={W // 2 + 3}:y={top}[b]")
    f.append(f"[b][fm0]overlay=x={(W // 2 - mapw) // 2}:y={map_y}[c]")
    f.append(f"[c][fm1]overlay=x={W // 2 + (W // 2 - mapw) // 2}:y={map_y}[d]")
    cur = "d"
    if legend:
        f.append(f"[d][lg0]overlay=x=5:y={leg_y}[d0]")
        f.append(f"[d0][lg1]overlay=x={W // 2 + 3}:y={leg_y}[d1]")
        cur = "d1"
    else:
        f.append("[lg0]nullsink")
        f.append("[lg1]nullsink")
    n = 0
    colours = {"left": "0xff9a3c", "right": "0x4cd964"}
    for side, x0 in (("left", 0), ("right", W // 2)):
        s = seg[side]
        n += 1
        nxt = f"t{n}"
        f.append(f"[{cur}]drawtext=fontfile={FONT}:text='{_esc(s['label'])}':expansion=none:fontsize=34:"
                 f"fontcolor={colours[side]}:x={x0}+({W // 2}-text_w)/2:y=18[{nxt}]")
        cur = nxt
        for li, line in enumerate(s.get("lines", [])[:4]):
            n += 1
            nxt = f"t{n}"
            f.append(f"[{cur}]drawtext=fontfile={FONT_REG}:text='{_esc(line)}':expansion=none:fontsize=24:"
                     f"fontcolor=white:x={x0}+({W // 2}-text_w)/2:y={text_y + li * 34}[{nxt}]")
            cur = nxt
    f.append(f"[{cur}]drawbox=x={W // 2 - 1}:y=0:w=2:h={H}:color=0x3a3d44:t=fill,format=yuv420p[out]")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(left), "-i", str(right),
           "-filter_complex", ";".join(f), "-map", "[out]", "-r", str(fps),
           "-c:v", "libx264", "-preset", "medium", "-crf", "18",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
           "-an", str(out)]
    subprocess.run(cmd, check=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("spec")
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args(argv)
    spec = json.loads(Path(a.spec).read_text())
    fps = int(spec.get("fps", 30))
    out = Path(spec.get("out", "data/demo_reel/compare.mp4"))
    if not out.is_absolute():
        out = REPO / out
    work = out.parent / (out.stem + "_work")
    work.mkdir(parents=True, exist_ok=True)
    demo, plan = build_demo_spec(spec, work / "sides.mp4")
    demo_path = work / "sides_spec.json"
    demo_path.write_text(json.dumps(demo, indent=1))
    print(f"rendering {len(demo['segments'])} demo_reel segments ...", flush=True)
    subprocess.run([sys.executable, str(REPO / "scripts/demo_reel.py"), str(demo_path),
                    "--jobs", str(a.jobs)], check=True, cwd=REPO)
    parts_dir = work / "sides_parts"
    final = []
    for i, p in enumerate(plan):
        if p[0] == "card":
            final.append(part_for(parts_dir, p[1], "card"))
        else:
            (li, ri), seg = p[1], p[2]
            lp, rp = part_for(parts_dir, li, "match"), part_for(parts_dir, ri, "match")
            key = f"{lp.stem}__{rp.stem}__" + str(abs(hash(json.dumps(seg, sort_keys=True))) % 10**10)
            dst = work / f"pair{i:03d}_{key[-40:]}.mp4"
            if not dst.is_file():
                print(f"[pair {i}] composing {seg['left']['replay_id'][:8]} | {seg['right']['replay_id'][:8]}", flush=True)
                compose_pair(lp, rp, seg, dst, fps, work)
            final.append(dst)
    lst = work / "final_concat.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in final))
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
                    "-map", "0:v", "-map", "1:a", "-shortest",
                    "-vf", "fps=%d,format=yuv420p" % fps,
                    "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                    "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(out)], check=True)
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
