"""Render moments of an (animated) SVG to PNG with headless Chrome, to check it frame by frame.

    .venv/bin/python -m scripts.cd_graphics.frames fig.svg 0 2.5 7 12.4
    .venv/bin/python -m scripts.cd_graphics.frames fig.svg --every 1 --loop 9       (--loop defaults to the SVG's)
    .venv/bin/python -m scripts.cd_graphics.frames fig.svg --every 0.5 --scale 2 --out /tmp/f

Writes into frames/<stem>/ next to the SVG (or --out): light_t<s>.png and dark_t<s>.png per time,
reduced_light.png / reduced_dark.png (prefers-reduced-motion: the base markup) and contact sheets
sheet_light.png / sheet_dark.png. The SVG is opened as the page itself so every CSS animation can be
paused and seeked (document.getAnimations); inside a Chief Delphi <img> it simply plays. Dark frames sit
on #1b1b1b, light on #ffffff, like the forum themes. Each run gets its own Chrome and its own debug port
(Chrome picks a free one), so several renders can run at once.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

BG = {"light": (255, 255, 255, 255), "dark": (27, 27, 27, 255)}
NAME_RE = re.compile(r"^(light_t|dark_t|reduced_|sheet_).*\.png$")


def chrome_binary():
    for name in (os.environ.get("CHROME"), "google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        if name and shutil.which(name):
            return shutil.which(name)
    raise SystemExit("no Chrome or Chromium found (set CHROME=/path/to/chrome)")


def loop_of(svg_text):
    """Longest animation duration in the SVG's CSS (the figure loop), or None."""
    d = [float(x) for x in re.findall(r"animation:\s*[\w-]+\s+([\d.]+)s", svg_text)]
    return max(d) if d else None


async def render(svg, times, scale=1.0):
    """{key: png bytes} for key light_t<t>, dark_t<t>, reduced_light, reduced_dark; plus the number
    of CSS animations found."""
    import websockets   # in the project .venv

    with tempfile.TemporaryDirectory(prefix="cdframes") as prof:
        proc = subprocess.Popen([chrome_binary(), "--headless=new", "--remote-debugging-port=0",
                                 f"--user-data-dir={prof}", "--hide-scrollbars", "--no-first-run",
                                 "--no-default-browser-check", "--allow-file-access-from-files", "about:blank"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        out, n_anim = {}, 0
        try:
            portfile, port = Path(prof) / "DevToolsActivePort", None
            for _ in range(150):                          # Chrome writes the port it chose here
                if portfile.exists() and portfile.read_text().strip():
                    port = int(portfile.read_text().split()[0])
                    break
                time.sleep(0.1)
            if port is None:
                raise RuntimeError("Chrome did not start (no DevToolsActivePort)")
            tabs = None
            for _ in range(50):
                try:
                    tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list"))
                    break
                except OSError:
                    time.sleep(0.1)
            ws_url = [tb for tb in tabs if tb["type"] == "page"][0]["webSocketDebuggerUrl"]
            async with websockets.connect(ws_url, max_size=None) as ws:
                n = 0

                async def cmd(method, **params):
                    nonlocal n
                    n += 1
                    await ws.send(json.dumps({"id": n, "method": method, "params": params}))
                    while True:
                        m = json.loads(await ws.recv())
                        if m.get("id") == n:
                            if "error" in m:
                                raise RuntimeError(f"{method}: {m['error']}")
                            return m.get("result", {})

                async def js(expr, wait=False):
                    r = await cmd("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=wait)
                    return r["result"].get("value")

                await cmd("Page.enable")
                for scheme, reduced in (("light", False), ("dark", False), ("light", True), ("dark", True)):
                    await cmd("Emulation.setEmulatedMedia", features=[
                        {"name": "prefers-color-scheme", "value": scheme},
                        {"name": "prefers-reduced-motion", "value": "reduce" if reduced else "no-preference"}])
                    r, g, b, _ = BG[scheme]
                    await cmd("Emulation.setDefaultBackgroundColorOverride", color={"r": r, "g": g, "b": b, "a": 1})
                    await cmd("Page.navigate", url=Path(svg).resolve().as_uri())
                    for _ in range(50):
                        if await js("document.readyState") == "complete":
                            break
                        await asyncio.sleep(0.05)
                    await asyncio.sleep(0.3)
                    w, h = await js("(()=>{const s=document.documentElement;const v=s.viewBox.baseVal;"
                                    "return [v.width||s.width.baseVal.value, v.height||s.height.baseVal.value]})()")
                    await cmd("Emulation.setDeviceMetricsOverride", width=int(w), height=int(h),
                              deviceScaleFactor=scale, mobile=False)
                    for t in ([0.0] if reduced else times):
                        k = await js(f"document.getAnimations().map(a=>{{a.pause();a.currentTime={t * 1000};}}).length")
                        n_anim = max(n_anim, k)
                        await js("new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))", wait=True)
                        shot = await cmd("Page.captureScreenshot", format="png",
                                         clip={"x": 0, "y": 0, "width": w, "height": h, "scale": 1})
                        out[f"reduced_{scheme}" if reduced else f"{scheme}_t{t:05.2f}"] = base64.b64decode(shot["data"])
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
    return out, n_anim


def contact_sheet(frames, scheme, cols=3, thumb_w=400):
    """Frames of one scheme in a grid, each under a labelled strip."""
    from PIL import Image, ImageDraw

    ims = [(k, Image.open(io.BytesIO(png))) for k, png in frames.items() if k.startswith(scheme)]
    if not ims:
        return None
    s = min(1.0, thumb_w / ims[0][1].width)
    tw_, th_ = round(ims[0][1].width * s), round(ims[0][1].height * s)
    cols = min(cols, len(ims))
    rows = -(-len(ims) // cols)
    sheet = Image.new("RGBA", (cols * (tw_ + 6), rows * (th_ + 26)), BG[scheme])
    d = ImageDraw.Draw(sheet)
    for i, (k, im) in enumerate(ims):
        x, y = (i % cols) * (tw_ + 6), (i // cols) * (th_ + 26)
        d.rectangle([x, y, x + tw_, y + 19], fill=(220, 50, 50, 255))
        d.text((x + 6, y + 4), k, fill=(255, 255, 255, 255))
        sheet.paste(im.resize((tw_, th_)), (x, y + 20))
    return sheet


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("svg")
    ap.add_argument("times", nargs="*", type=float, help="loop seconds to render")
    ap.add_argument("--every", type=float, help="also render every S seconds across the loop")
    ap.add_argument("--loop", type=float, help="loop length for --every (default: read from the SVG)")
    ap.add_argument("--scale", type=float, default=1.0, help="device pixel ratio (2 = sharper frames)")
    ap.add_argument("--out", help="output folder (default: frames/<stem>/ next to the SVG)")
    a = ap.parse_intermixed_args(argv)          # times may come before or after the options
    svg = Path(a.svg).resolve()
    times = list(a.times)
    if a.every:
        loop = a.loop or loop_of(svg.read_text(encoding="utf-8"))
        if not loop:
            ap.error("--every needs --loop (no animation duration found in the SVG)")
        k = 0.0
        while k < loop - 1e-9:
            times.append(round(k, 3))
            k += a.every
    times = sorted(set(times)) or [0.0]
    frames, n_anim = asyncio.run(render(svg, times, a.scale))
    dst = Path(a.out) if a.out else svg.parent / "frames" / svg.stem
    dst.mkdir(parents=True, exist_ok=True)
    for old in dst.iterdir():                  # frames from an earlier run with other times
        if NAME_RE.match(old.name):
            old.unlink()
    for key, png in frames.items():
        (dst / f"{key}.png").write_bytes(png)
    for scheme in ("light", "dark"):
        sheet = contact_sheet(frames, scheme)
        if sheet is not None:
            sheet.save(dst / f"sheet_{scheme}.png")
    print(f"{svg.name}: {n_anim} CSS animations, {len(times)} times x light/dark + reduced -> {dst}")


if __name__ == "__main__":
    main()
