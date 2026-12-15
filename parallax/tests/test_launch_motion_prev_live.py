"""Live pipeline: the launch detector diffs a frame against fi-2 when fi-1 is a
camera copy of it (progressive 30p-in-60p broadcasts, e.g. 2026cabl)."""
from types import SimpleNamespace

import numpy as np

import web.app as app_mod


class _Stop(Exception):
    pass


class _View:
    def __init__(self, name, crop):
        self.name, self.crop, self.masks = name, crop, []

    def extract(self, frame):
        x, y, w, h = self.crop
        return frame[y:y + h, x:x + w].copy()


def _frames():
    rng = np.random.default_rng(1)
    prev2 = rng.integers(40, 200, (1080, 1920, 3), dtype=np.uint8)
    cur = prev2.copy()
    cur[300:500, 600:900] = 255 - cur[300:500, 600:900]      # the camera image moved
    prev1 = cur.copy()                                        # fi-1: a copy of fi ...
    prev1[900:1000, 700:1200] = 0                             # ... below the main crop, the sponsor panel animates
    return prev2, prev1, cur


def _launch_prev(cur, prev1, prev2):
    seen = {}

    def update(t_s, view_frames, robots_by_view, **kw):
        seen.update(kw)
        raise _Stop()                                         # skip the rest of the step

    job = SimpleNamespace(
        _floor_fuel_tracker=SimpleNamespace(view_maps={"main": None}),
        views=[_View("main", (0, 0, 1920, 721))],
        video_fps=60.0, person_model=None, _floor_fuel_persons_t=0.0, _floor_fuel_persons={},
        match_periods=None, _fuel_launch_detector=SimpleNamespace(update=update),
        match_blue_teams=[], match_red_teams=[],
    )
    app_mod.InferenceJob._step_floor_fuel(job, 1200, cur, [], {}, [],
                                          prev_frame=prev1, prev2_frame=prev2)
    assert "prev_view_frames" in seen, "launch detector was not reached"
    return seen["prev_view_frames"]


def test_live_step_uses_fi_minus_2_when_fi_minus_1_is_a_copy():
    prev2, prev1, cur = _frames()
    pv = _launch_prev(cur, prev1, prev2)
    assert np.array_equal(pv["main"], prev2[:721])


def test_live_step_keeps_a_real_fi_minus_1():
    prev2, _prev1, cur = _frames()
    pv = _launch_prev(cur, prev2, None)                       # fi-1 differs from fi
    assert np.array_equal(pv["main"], prev2[:721])


def test_live_step_without_fi_minus_1_passes_none():
    prev2, _prev1, cur = _frames()
    assert _launch_prev(cur, None, prev2) is None
