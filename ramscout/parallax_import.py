"""Import Parallax / RoboScout Vision scouting envelopes into the Scoutbook.

Accepts the Parallax metric envelope shape
(``schema: frc-vision-scorer.scouting``) or a whole-event export
(``schema: frc-vision-scorer.scouting-export``) and merges team rows into
``data/scout_book.json`` so Pick List / Teams / Sheets stay in one place.
"""

from __future__ import annotations

from typing import Any

from ramscout.scoutbook import load_scout_book, save_scout_book


def _team_card(event_key: str, metric: str, team_key: str, row: dict[str, Any]) -> dict[str, Any]:
    team = str(row.get("team_number") or team_key).replace("frc", "").strip()
    card = {
        "team": team,
        "source": "roboscout_vision",
        "metric": metric,
        "_match": event_key,
        "_event": event_key,
    }
    # Pass through useful numeric scouting fields when present
    for key in (
        "auto_cycles",
        "teleop_cycles",
        "cycles",
        "defense_s",
        "defense_time_s",
        "path_length_m",
        "path_length_in",
        "speed_mps",
        "stuck_s",
        "hub_time_s",
        "role",
        "scout_role",
    ):
        if key in row and row[key] is not None:
            card[key] = row[key]
    # Keep a compact extras blob for Sheets / future metrics
    extras = {k: v for k, v in row.items() if k not in card and k != "team_number"}
    if extras:
        card["vision_metrics"] = extras
    return card


def envelopes_to_cards(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten one envelope or a whole-event export into scout cards."""
    cards: list[dict[str, Any]] = []
    schema = str(payload.get("schema") or "")

    if schema.endswith("scouting-export") or "envelopes" in payload:
        event_key = str(payload.get("event_key") or "")
        for env in payload.get("envelopes") or []:
            cards.extend(envelopes_to_cards(env if isinstance(env, dict) else {}))
        # Also index lineup teams from matches when no envelopes yet
        if not cards:
            for match in payload.get("matches") or []:
                mk = str(match.get("match_key") or event_key)
                for alliance in ("red", "blue"):
                    for team in match.get("alliances", {}).get(alliance) or []:
                        if team is None:
                            continue
                        cards.append(
                            {
                                "team": str(team).replace("frc", ""),
                                "source": "roboscout_vision",
                                "metric": "lineup",
                                "_match": mk,
                                "_event": event_key,
                                "alliance": alliance,
                            }
                        )
        return cards

    event_key = str(payload.get("event_key") or "")
    metric = str(payload.get("metric") or "scouting")
    teams = payload.get("teams") or {}
    for team_key, row in teams.items():
        if not isinstance(row, dict):
            continue
        cards.append(_team_card(event_key, metric, str(team_key), row))
    return cards


def import_vision_payload(payload: dict[str, Any], *, replace_event: bool = False) -> dict[str, Any]:
    """Merge vision scouting payload into the on-disk scout book.

    When ``replace_event`` is true, drop existing cards for the same event_key
    that came from ``roboscout_vision`` before inserting the new set.
    """
    new_cards = envelopes_to_cards(payload)
    event_key = str(payload.get("event_key") or "")
    book = load_scout_book()
    cards = list(book.get("cards") or [])
    if replace_event and event_key:
        cards = [
            c
            for c in cards
            if not (
                c.get("source") == "roboscout_vision"
                and (c.get("_event") == event_key or c.get("_match") == event_key)
            )
        ]
    # De-dupe by (team, metric, event)
    seen = {(str(c.get("team")), str(c.get("metric")), str(c.get("_event") or c.get("_match"))) for c in cards}
    added = 0
    for card in new_cards:
        key = (str(card.get("team")), str(card.get("metric")), str(card.get("_event") or card.get("_match")))
        if key in seen:
            continue
        cards.append(card)
        seen.add(key)
        added += 1
    book["cards"] = cards
    if event_key:
        matches = list(book.get("matches") or [])
        vision_id = f"vision:{event_key}"
        ids = set()
        for m in matches:
            if isinstance(m, dict):
                ids.add(str(m.get("id") or m.get("job_id") or m.get("match_key") or m.get("event_key") or ""))
            elif m is not None:
                ids.add(str(m))
        if vision_id not in ids and event_key not in ids:
            matches.append(
                {
                    "id": vision_id,
                    "event_key": event_key,
                    "match_key": event_key,
                    "source": "roboscout_vision",
                }
            )
            book["matches"] = matches
    save_scout_book(book)
    return {
        "ok": True,
        "event_key": event_key,
        "cards_added": added,
        "cards_total": len(cards),
        "schema": payload.get("schema"),
    }
