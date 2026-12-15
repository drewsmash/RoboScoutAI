"""Check figures the way Chief Delphi will treat them, and build a light/dark preview page.

    .venv/bin/python -m scripts.cd_graphics.preview data/demo_reel/<post>/anim/
    .venv/bin/python -m scripts.cd_graphics.preview a.svg b.svg --out /tmp/check

For every SVG: what Discourse's upload cleaner does to it (discourse.check), the size the post draws it
at (fit into 690 x 500), its @keyframes count and KB. Writes the cleaned copies (what CD stores) to
<out>/cd_clean/ and <out>/cd_preview.html: every cleaned figure as an <img> at CD's size in a light pane
and a dark pane side by side (CSS color-scheme, which is how CD's palettes reach the image), with the
uncleaned original under a <details> when the cleaner changes it. <out> defaults to the folder of the
first input. Exits 1 if the cleaner would change any file.
"""
from __future__ import annotations

import argparse
import html
import os
import sys
from pathlib import Path

from . import discourse


def collect(inputs):
    files = []
    for s in inputs:
        p = Path(s)
        files += sorted(p.glob("*.svg")) if p.is_dir() else [p]
    names = [f.name for f in files]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        raise SystemExit(f"two inputs share a file name: {sorted(dup)}")
    return files


def report(p):
    raw = p.read_text(encoding="utf-8")
    chk = discourse.check(raw)
    w, h = discourse.svg_size(raw)
    dw, dh = discourse.cd_display_size(w, h)
    n_kf = discourse.census(raw).style.count("@keyframes")
    return {"path": p, "w": w, "h": h, "dw": dw, "dh": dh, "kf": n_kf, "kb": p.stat().st_size / 1024, "check": chk}


def page(rows, out):
    panes = []
    for scheme, bg, fg in (("light", "#ffffff", "#222"), ("dark", "#1b1b1b", "#ddd")):
        items = []
        for r in rows:
            name = html.escape(r["path"].name)
            chk = r["check"]
            cap = (f'{r["w"]:.0f}x{r["h"]:.0f}, drawn {r["dw"]}x{r["dh"]}, {r["kb"]:.0f} KB, {r["kf"]} @keyframes, '
                   f'cleaner {html.escape(chk.summary())}')
            item = (f'<h3>{name}</h3><p class="cap">{cap}</p>'
                    f'<img src="cd_clean/{name}" width="{r["dw"]}" height="{r["dh"]}" alt="{name}">')
            if not chk.keeps_all:
                src = html.escape(Path(os.path.relpath(r["path"].resolve(), out.resolve())).as_posix())
                item += (f'<details><summary>original, before the cleaner (differs)</summary>'
                         f'<img src="{src}" width="{r["dw"]}" height="{r["dh"]}" alt="{name} original"></details>')
            items.append(item)
        panes.append(f'<section style="color-scheme:{scheme};background:{bg};color:{fg}">'
                     f'<h2>{scheme}</h2>{"".join(items)}</section>')
    return ('<!doctype html><meta charset="utf-8"><title>Chief Delphi preview</title>'
            '<style>body{margin:0;font-family:system-ui,sans-serif;display:flex;align-items:flex-start}'
            'section{padding:12px 16px;width:720px;box-sizing:border-box;min-height:100vh}'
            'h3{margin:22px 0 2px;font-size:15px}.cap{margin:0 0 8px;font-size:12px;opacity:.75}'
            'img{display:block}</style>' + "".join(panes))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("inputs", nargs="+", help="SVG files and/or folders of SVGs")
    ap.add_argument("--out", help="where cd_clean/ and cd_preview.html go (default: folder of the first input)")
    a = ap.parse_args(argv)
    files = collect(a.inputs)
    if not files:
        raise SystemExit("no SVGs found")
    first = Path(a.inputs[0])
    out = Path(a.out) if a.out else (first if first.is_dir() else first.parent)
    (out / "cd_clean").mkdir(parents=True, exist_ok=True)
    rows, ok = [], True
    for p in files:
        r = report(p)
        (out / "cd_clean" / p.name).write_text(r["check"].cleaned, encoding="utf-8")
        ok &= r["check"].keeps_all
        print(f'{p.name}: {r["w"]:.0f}x{r["h"]:.0f} {r["kb"]:.0f} KB, {r["kf"]} @keyframes -> CD draws '
              f'{r["dw"]}x{r["dh"]}; cleaner: {r["check"].summary()}')
        rows.append(r)
    (out / "cd_preview.html").write_text(page(rows, out), encoding="utf-8")
    print(f"wrote {out / 'cd_preview.html'} and {len(rows)} cleaned copies in {out / 'cd_clean'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
