# camera_segments live A/B (Nov 28 2026)

These are full-match jobs on :8004 serving the camera-segments branch. Each arm ran through
`scripts/ab_camera_segments.py`. The calibration store was snapshotted and restored for every arm,
and versions adopted during the A/B were moved to `quarantine/<arm>/`, so none were kept.
GT is the 5-robot qm8 annotation (`full` period, force alignment). The table also includes the
exact-truth Manta sim.

Commits:
- 20118d5f: first A/B, plain knob.
- b612c72c: "fix", which re-solves main first after a detected move.
- 8af4d64a: "bridge", which bridges small-move gaps. Moves of 24 px or less that settle
  are split at their midpoint instead of being cut out.

## GT arms

Columns: `cov` is coverage, `err` is median error in metres, `right` is label correct, `wrong-robot`
is label on the wrong robot, and `sw` is slot switches.

| arm | what | cov | err | right | wrong-robot | sw |
|---|---|---|---|---|---|---|
| q8orig_off | real qm8, no move | 0.819 | 0.457 | 0.636 | 0.117 | 142 |
| q8orig_on | knob on (spurious corner_left split cut 4.8 s) | 0.824 | 0.452 | 0.628 | 0.110 | 137 |
| q8orig_on_fix | same config, re-run | 0.822 | 0.452 | 0.577 | 0.110 | 131 |
| q8orig_on_bridge | spurious split now bridged | 0.811 | 0.452 | 0.572 | 0.100 | 141 |
| main95_off | qm8 + synthetic MAIN move at 95 s | 0.700 | 0.576 | 0.545 | 0.229 | 153 |
| main95_on | knob on, main kept old calib (tag check 0.31 m < 0.50 gate) | 0.707 | 0.576 | 0.556 | 0.234 | 139 |
| **main95_on_fix** | main re-solved first (pose re-solve 0.03 m) | **0.793** | 0.480 | **0.596** | **0.112** | 117 |
| cl70_off / on | qm8 + synthetic corner_left move at 70 s | 0.815 / 0.818 | 0.465 / 0.463 | 0.653 / 0.663 | 0.090 / 0.090 | 108 / 124 |
| crbump80_off / on | qm8 + synthetic corner_right bump at 80 s | 0.788 / 0.813 | 0.451 / 0.463 | 0.654 / 0.648 | 0.100 / 0.094 | 107 / 142 |
| msim_orig_off | Manta sim, no move (ceiling) | 0.822 | 0.306 | 0.741 | 0.022 | 43 |
| msim_cr60_off | sim + corner_right move at 60 s (corner dropped) | 0.680 | 0.419 | 0.583 | 0.256 | 72 |
| msim_cr60_on (+rep) | knob on, deterministic (rep identical) | 0.631 | 0.406 | 0.546 | 0.236 | 78 |
| msim_cr60_on_transfer | knob on + registration transfer (513d5a30) | 0.636 | 0.406 | 0.555 | 0.235 | 79 |
| **msim_null_off** | **sim re-encoded, NO move (the fair baseline)** | **0.631** | 0.406 | 0.534 | 0.242 | 79 |
| q8null_off | qm8 re-encoded, no move | 0.819 | 0.459 | 0.621 | 0.097 | 114 |

Two notes on noise:
- q8orig_on and q8orig_on_fix had identical configs and differ by 5 points on `right`. That is
  the run-to-run noise for `right` on qm8. Coverage and wrong-robot are stable to about ±0.01.
- Jev returned 100% errors in every arm (`ok 0`), so window and identity reads ran without Jev.
  This was the same in every arm, but absolute `right` numbers are lower than they would be with Jev.

## Real-move matches without GT (proxy: visible robots per frame, from the live radar)

qm41 has a real main move at 17.7–24.3 s (16 px slow creep) and corner_left moves at 28.6 s
(93 px) and 85.6 s (14 px).

| arm | whole match | 17–25 s | after 25 s |
|---|---|---|---|
| off | 4.61 | 4.80 | 4.58 |
| on | 4.48 | 2.98 | 4.64 |
| on_fix | 4.51 | 2.98 | 4.67 |
| on_bridge | 4.56 | **4.94** | 4.62 |

## Findings

1. **A big main move only recovers with re-solve-first** (b612c72c). The pre-move main
   calibration passed the 0.50 m tag check at 0.31 m, but it was wrong enough to roughly double
   wrong-robot labels. Re-solving first recovered most of the gap to the no-move run
   (cov 0.70 → 0.79 against 0.82; wrong-robot 0.23 → 0.11 against 0.12).
2. **Small slow moves should be bridged, not cut** (8af4d64a). The 16 px creep on qm41 cut main
   for 7.4 s. Bridging brings 17–25 s back to the OFF level, and the late corner_left segment is
   still re-solved. The spurious qm8 corner_left split (an occluding robot, 0.9 px "move") is also
   bridged now.
3. **Corner moves on real qm8 (cl70, crbump80): small or neutral gains.** OFF drops the moved corner
   for the whole match, and qm8's main covers most of what the corner sees.
4. **The sim corner_right move does recover (resolved Nov 29).** It only looked unrecovered
   because the baseline was wrong. `make_synthetic_camera_move.py` re-encodes the WHOLE video
   (libx264 crf 16). Before the move, the cr60 frames are bit-identical to a no-move re-encode,
   and both differ from the original by a mean of 2.24 levels per pixel. This sim is very
   sensitive to that: the no-move re-encode (`msim_null_off`) scores 0.631, against 0.822 for
   the original. The knob-on runs reach exactly that level (0.631, and 0.636 with transfer;
   seg0 / seg1 0.51 / 0.70 in each). On qm8 the re-encode costs nothing (`q8null_off` 0.819,
   same as the original 0.819), so the qm8 comparisons above stand. Compare a synthetic move
   with its own null re-encode, never with the original upload.
   Along the way, the live radar's "missing" R1 turned out to be a phantom. It is a static
   structure seen only by corner_right, with no GT robot nearby, which finalize's track-verdict
   prune correctly drops once the slice cut ends that track.
5. **Registration transfer (branch corner-transfer).** The sim's post-move slice used a fresh
   solve from 7 landmarks + 2 tags. It fit its own points but was off at the far end:
   median 0.22 m, far-half median 0.83 m, max 1.63 m against exact truth.
   `web/field/calib_transfer.py` instead carries the previous segment's calibration onto the
   new framing as a rotation/zoom about the same camera centre, fitted to the ORB matches as
   rays through the old lens. That gives median 0.014 m and max 0.04 m, and the step takes
   5 s instead of 30 s. On real 2026cur bumps (rotations of 3.7–13.9°), tags not used in the
   fit agree at 0.014–0.051 m, against 0.006–0.04 m for the pose re-solve on its own fitted
   tags. Live tracking on the sim does not change (0.636 vs 0.631): this sim's corner_right
   adds little either way (null 0.631 vs corner dropped 0.68). So the win is calibration
   accuracy and speed, which shows up wherever a corner's far field matters.
6. Cost: segmentation takes 7–26 s per job, plus 5–35 s per re-solved segment.
