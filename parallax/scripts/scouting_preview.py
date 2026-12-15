#!/usr/bin/env python3
"""Lightweight /scouting preview server: only the scouting API + static files.

Avoids importing web/app.py (models, job runner) so scouting UI work can be
checked without the full :8004 server.

  .venv/bin/python scripts/scouting_preview.py --port 8011
  -> http://localhost:8011/scouting
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from fastapi import FastAPI  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from web.scouting.api import router as scouting_router  # noqa: E402

STATIC_DIR = REPO / "web" / "static"

app = FastAPI(title="scouting preview")


@app.get("/scouting")
async def scouting_page():
    return FileResponse(STATIC_DIR / "scouting.html")


app.include_router(scouting_router)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


if __name__ == "__main__":
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8011)
    a = ap.parse_args()
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
