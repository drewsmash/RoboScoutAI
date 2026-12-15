"""Year-specific FRC game layouts, field art, and overlay crop bands.

Game packs live in ``ramscout/games/<year>.json``. Copy
``_template_2027.json`` (or the newest template) when Kickoff drops a new game.
Parallax seasons (AprilTag layouts, structures, scouting metrics) are listed
alongside RoboScoutAI packs via :func:`public_game` / :func:`new_season_plan`.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from ramscout.paths import bundle_root

GAMES_DIR = bundle_root() / "ramscout" / "games"
DEFAULT_YEAR = 2026


@lru_cache(maxsize=8)
def load_game(year: int | None = None) -> dict[str, Any]:
    """Load a year config. Falls back to the newest shipped year."""
    wanted = int(year or DEFAULT_YEAR)
    path = GAMES_DIR / f"{wanted}.json"
    if not path.exists():
        years = available_years()
        if not years:
            raise FileNotFoundError(f"No game configs in {GAMES_DIR}")
        path = GAMES_DIR / f"{years[-1]}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["requested_year"] = wanted
    data["config_year"] = int(data.get("year") or wanted)
    data["year_fallback"] = data["config_year"] != wanted
    return data


def available_years() -> list[int]:
    years = []
    for path in GAMES_DIR.glob("*.json"):
        if path.name.startswith("_"):
            continue
        try:
            years.append(int(path.stem))
        except ValueError:
            continue
    return sorted(years)


def templates() -> list[str]:
    return sorted(p.name for p in GAMES_DIR.glob("_template_*.json"))


def public_game(year: int | None = None) -> dict[str, Any]:
    game = load_game(year)
    timing = game.get("timing") or {}
    field = game.get("field") or {}
    return {
        "year": game.get("config_year"),
        "requested_year": game.get("requested_year"),
        "name": game.get("name"),
        "status": game.get("status") or "shipped",
        "field_image": game.get("field_image"),
        "robot_icons": game.get("robot_icons") or {},
        "length_in": field.get("length_in"),
        "width_in": field.get("width_in"),
        "alliance_depth_in": field.get("alliance_depth_in"),
        "auto_end_s": timing.get("auto_end_s"),
        "endgame_start_s": timing.get("endgame_start_s"),
        "match_end_s": timing.get("match_end_s"),
        "landmarks": game.get("landmarks") or {},
        "overlay": game.get("overlay") or {},
        "year_fallback": game.get("year_fallback", False),
        "available_years": available_years(),
        "templates": templates(),
        "upgrade": game.get("upgrade") or {},
        "parallax_season": game.get("parallax_season") or {},
        "apriltag_layout": game.get("apriltag_layout"),
        "scoring_plugin": game.get("scoring_plugin"),
        "field_keypoints_weights": game.get("field_keypoints_weights"),
    }


def new_season_plan(year: int = 2027) -> dict[str, Any]:
    """Unified checklist for standing up a year in RoboScoutAI + Parallax."""
    from ramscout.parallax_bridge import new_game_checklist, seasons_summary

    template = GAMES_DIR / f"_template_{year}.json"
    return {
        "year": year,
        "roboscout_game_json": f"ramscout/games/{year}.json",
        "template_exists": template.is_file(),
        "template_path": str(template.relative_to(bundle_root())) if template.is_file() else None,
        "field_art": f"web/fields/{year}.png",
        "parallax": new_game_checklist(year),
        "parallax_field_layouts": seasons_summary(),
        "own_it": [
            "Done: RoboScout Vision brand + cyan tokens on the parallax/ UI",
            "Done: TEAM_READER=local by default in Docker; Jev optional",
            "Done: POST /api/parallax/import → Scoutbook / Sheets",
            "Done: Docker Compose with ROBOSCOUT_PORT / PARALLAX_PORT from .env.docker",
            "Next: hand-track district matches; tune metrics vs human sheets; AGPL source offer if hosted",
        ],
        "improve": [
            "Per-robot scoring once the new game manual is out (Parallax gap)",
            "Live event swarm mode for quals cadence (deploy/runpod swarm live)",
            "Ground-truth annotator loop before changing tracker defaults",
            "Game-piece tracking for the new object class",
            "Faster potato / CPU path for pits without a 24 GB GPU",
        ],
    }
