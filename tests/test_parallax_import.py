from ramscout.parallax_import import envelopes_to_cards, import_vision_payload


def test_envelope_flattens_team_rows():
    cards = envelopes_to_cards(
        {
            "schema": "frc-vision-scorer.scouting",
            "event_key": "2026cur",
            "metric": "defense",
            "teams": {
                "2102": {"team_number": 2102, "defense_s": 12.5},
                "3128": {"team_number": 3128, "defense_s": 4.0},
            },
        }
    )
    assert len(cards) == 2
    assert {c["team"] for c in cards} == {"2102", "3128"}
    assert cards[0]["source"] == "roboscout_vision"


def test_import_writes_scoutbook(tmp_path, monkeypatch):
    monkeypatch.setenv("ROBOSCOUT_DATA", str(tmp_path))
    monkeypatch.setenv("RAMSCOUT_DATA", str(tmp_path))
    result = import_vision_payload(
        {
            "schema": "frc-vision-scorer.scouting",
            "event_key": "2026test",
            "metric": "cycles",
            "teams": {"1234": {"team_number": 1234, "cycles": 9}},
        }
    )
    assert result["ok"] is True
    assert result["cards_added"] == 1
    # second import without replace should not duplicate
    again = import_vision_payload(
        {
            "schema": "frc-vision-scorer.scouting",
            "event_key": "2026test",
            "metric": "cycles",
            "teams": {"1234": {"team_number": 1234, "cycles": 9}},
        }
    )
    assert again["cards_added"] == 0
