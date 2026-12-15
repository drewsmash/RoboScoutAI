"""Back-face state masks (scripts/reef_events.py) and the scorer-mask
helpers (scripts/reef_scorer_masks.py); no video, no GPU."""
import numpy as np
import pytest

from scripts import reef_events as E
from scripts import reef_scorer_masks as M
from web.field import reef_timeline as rt


def test_state_matrix_from_solution_dicts():
    periods = rt.Periods(auto_start=5.0, auto_end=20.0, teleop_start=23.0, match_end=160.0, fps=30.0)
    sols = [{"key": "a", "case": "filled", "fill_t": 30.0, "remove_t": None, "window": [23.0, 160.0]},
            {"key": "b", "case": "knocked_off", "fill_t": 30.0, "remove_t": 50.0, "window": [23.0, 160.0]},
            {"key": "c", "case": "empty", "fill_t": None, "remove_t": None, "window": [23.0, 160.0]},
            {"key": "d", "case": "filled", "fill_t": None, "remove_t": None, "window": [23.0, 160.0]}]
    t = np.array([10.0, 25.0, 40.0, 60.0])
    full = E.state_matrix(t, sols, ["a", "b", "c", "d", "e"], periods)
    assert full[:, 0].tolist() == [False, False, True, True]
    assert full[:, 1].tolist() == [False, False, True, False]     # off again after removal
    assert not full[:, 2].any() and not full[:, 4].any()          # empty / unsolved
    assert full[:, 3].tolist() == [False, True, True, True]       # untimed fill: masked from window start


def test_box_at_interpolates_and_refuses_long_gaps():
    tr = (np.array([0.0, 3.0, 100.0]), np.array([[0, 0, 10, 10], [3, 0, 13, 10], [50, 50, 60, 60]], float),
          np.zeros(3, bool))
    assert M.box_at(tr, 1.0, 30)[0] == pytest.approx(1.0)
    assert M.box_at(tr, 50.0, 30) is None                         # 97-frame gap: no box
    assert M.box_at(tr, 105.0, 30)[0] == pytest.approx(50.0)      # held just past the end
    assert M.box_at(tr, 130.0, 30) is None


def test_mask_polys_rejects_exploded_and_split_masks():
    box = (40, 40, 100, 140)
    m = np.zeros((200, 200), bool)
    m[50:130, 45:95] = True
    polys = M.mask_polys(m, box)
    assert polys and len(polys) == 1 and len(polys[0]) >= 4
    assert M.mask_polys(np.zeros((200, 200), bool), box) is None             # empty
    assert M.mask_polys(np.ones((200, 200), bool), box) is None              # exploded
    two = np.zeros((200, 200), bool)
    two[45:135, 42:66] = True
    two[45:135, 76:98] = True
    assert M.mask_polys(two, box) is None                                    # two equal blobs
