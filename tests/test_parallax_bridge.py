from ramscout import parallax_bridge
from ramscout.gameconfig import new_season_plan, public_game, templates


def test_parallax_tree_is_vendored():
    assert parallax_bridge.available()
    assert parallax_bridge.upstream_pin()
    st = parallax_bridge.status()
    assert st["license"] == "AGPL-3.0-only"
    assert st["weights_total"] >= 5
    assert (parallax_bridge.PARALLAX_ROOT / "LICENSE").is_file()


def test_parallax_seasons_list_field_layouts():
    seasons = parallax_bridge.seasons_summary()
    stems = {s["stem"] for s in seasons}
    assert any("2026" in s for s in stems)
    assert any("2025" in s for s in stems)


def test_new_game_checklist_mentions_keypoints_and_season():
    plan = parallax_bridge.new_game_checklist(2027)
    assert plan["year"] == 2027
    assert plan["carries_over"]
    paths = " ".join(step["where"] for step in plan["must_update"])
    assert "season.py" in paths
    assert "field_keypoints_2027" in paths


def test_gameconfig_exposes_templates_and_season_plan():
    assert "_template_2027.json" in templates()
    pub = public_game(2026)
    assert "templates" in pub
    plan = new_season_plan(2027)
    assert plan["template_exists"] is True
    assert plan["parallax"]["year"] == 2027
    assert plan["own_it"]
    assert plan["improve"]
