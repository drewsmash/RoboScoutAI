#!/usr/bin/env python3
"""Download essential Parallax model weights from Hugging Face.

Usage:
  python scripts/fetch_parallax_weights.py
  python scripts/fetch_parallax_weights.py --dry-run
  HF_TOKEN=hf_... python scripts/fetch_parallax_weights.py

Requires: pip install huggingface_hub
SAM 3 is gated separately — request access to facebook/sam3, then set HF_TOKEN.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ramscout.parallax_bridge import ESSENTIAL_WEIGHTS, PARALLAX_ROOT, weights_status  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true", help="Re-download even if present")
    args = parser.parse_args()

    if not PARALLAX_ROOT.is_dir():
        print(f"parallax/ missing at {PARALLAX_ROOT}", file=sys.stderr)
        return 1

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("Install huggingface_hub: pip install huggingface_hub", file=sys.stderr)
        return 1

    status = {row["path"]: row for row in weights_status()}
    ok = 0
    for spec in ESSENTIAL_WEIGHTS:
        dest = PARALLAX_ROOT / spec["path"]
        info = status.get(spec["path"]) or {}
        if info.get("ready") and not args.force:
            print(f"OK  {spec['path']} ({info.get('bytes')} bytes)")
            ok += 1
            continue
        print(f"GET {spec['hf_repo']} / {spec['hf_file']} -> {spec['path']}")
        if args.dry_run:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            cached = hf_hub_download(
                repo_id=spec["hf_repo"],
                filename=spec["hf_file"],
                local_dir=str(dest.parent),
                local_dir_use_symlinks=False,
            )
            cached_path = Path(cached)
            if cached_path.resolve() != dest.resolve():
                # huggingface may keep the original filename; rename/copy into place
                if cached_path.name != dest.name:
                    dest.write_bytes(cached_path.read_bytes())
        except Exception as exc:  # noqa: BLE001
            # Fall back: try downloading best.pt style names from the repo root listing
            print(f"  failed ({exc}); trying common alternate names…")
            alt_names = ["best.pt", Path(spec["path"]).name, spec["hf_file"]]
            success = False
            for name in alt_names:
                try:
                    cached = hf_hub_download(repo_id=spec["hf_repo"], filename=name)
                    dest.write_bytes(Path(cached).read_bytes())
                    success = True
                    break
                except Exception:
                    continue
            if not success:
                print(f"  SKIP {spec['path']}: download failed", file=sys.stderr)
                continue
        print(f"  wrote {dest} ({dest.stat().st_size} bytes)")
        ok += 1

    print(f"Ready {ok}/{len(ESSENTIAL_WEIGHTS)} essential weights under {PARALLAX_ROOT}")
    return 0 if ok == len(ESSENTIAL_WEIGHTS) or args.dry_run else 2


if __name__ == "__main__":
    raise SystemExit(main())
