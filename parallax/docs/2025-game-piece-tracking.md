# 2025 REEFSCAPE game-piece tracking: plan and resources (Dec 2026)

**Why 2025.** The 2027 game isn't out yet. 2025 is the closest rehearsal: two
distinct game pieces instead of 2026's sea of FUEL, scoring by level, and a lot
of public ground truth. Goals:

1. **Scored:** which robot scored which CORAL at which level and branch, plus
   ALGAE in the NET and the PROCESSOR.
2. **Ground:** CORAL and ALGAE on the carpet, tracked over time.

**The split.** TBA/FMS tells us **where**: which branches were full at the end
of AUTO and at the end of the match, and the NET/PROCESSOR counts. Human
scorekeepers enter that by hand during the match, so neither the score bar nor
the record says **when** a piece was scored. Our job is to work out **when**
and **by which robot** each of those known placements happened. The TBA end
state is a hard constraint the video answer must agree with. The score bar is
at most a loose, lag-tolerant hint, never a timestamp.

Field geometry, broadcast layout and what is still 2026-locked are in
`data/field/FIELD_REFERENCE_2025.md`.

## Resources

| What | Where | Notes |
|---|---|---|
| Game manual (V13) | `data/prior_years/2025_resources/2025GameManual.pdf` (git-ignored) | §5.3 REEF dimensions, §6.5 scoring rules, Figure 5-8 branch letters |
| Tag layouts, 2D field, 3D wireframe | `data/field/2025-reefscape-*.json`, `advantagescope/`, `wireframes/` | The wireframe's REEF has no branches (z ≤ 1.37 m). |
| REEF slot geometry | `web/field/reef_geometry.py` | 72 CORAL slots (2 REEFs × 12 branches × L2–L4) + 12 trough zones. Checked on 2025hop main + both REEF cameras (`scripts/reef_slot_overlay.py`). |
| TBA REEF ground truth | `web/field/reef_gt.py`; `data/prior_years/<event>/reef_gt.json` (git-ignored) | Per alliance, per branch, per level, end of AUTO and end of match; trough counts; NET/PROCESSOR ALGAE; LEAVE + endgame per station (`scripts/fetch_2025_resources.py`). |
| Match videos | `data/prior_years/<event>/<match_key>.mp4` (git-ignored) | 484 with TBA video: 2025gal 140, bcvi 96, casd 92, caph 91, cafr 65 (plus 2025hop_qm2). The offseasons (cabl, casnd, cafb) have no TBA video. |
| Manta Sim 2025 truth | `data/sonar/legacy2025/` (git-excluded) + `scripts/manta_sim_2025_truth.py` | Exact per-score robot / branch / level / time from 3128's headless engine. No images yet (see below). |
| Existing 2025 tracking | 58 `2025hop` replays, 2025hop calibrations, `2025hop_qm2` robot GT | Robot tracking already runs on 2025 footage. |
| 3128 match scouting | Their scouting API, **not open to our key for 2025 yet** (see below) | Per robot per match: `auto/tele_l1..l4` (+ `_miss`), `auto/tele_algae_processor/net`, `dealgae`, `climb_level`, `leave`, `defending_time` |

### TBA ground truth: "where", exact

Each 2025 breakdown has `autoReef` (end of AUTO) and `teleopReef` (end of
match): `topRow`/`midRow`/`botRow` = L4/L3/L2, `nodeA..nodeL` booleans.
Branch booleans are cumulative. `teleopReef.trough` counts TELEOP L1 only. A
CORAL scored in AUTO and knocked off in TELEOP loses its AUTO points (§6.5.1).
Under those rules the booleans reproduce the official coral points in
**1986/1992** alliance-matches across 10 events (`coral_points_consistent`
marks the rest).

### 3128's 2025 scouting: how to unlock it

3128 scouted 7 events in full: 2025gal, bcvi, casd, caph, cabl, casnd, cafr.
Their API serves 2026 to our key but not 2025 yet (our key gets no robots
for `2025gal` qual 8). **The ask to 3128: open 2025 (and 2024) to our key.**
Their per-robot rows are a TEST SET for "who scored": never a training or
tuning signal, and like all of their data they never go in this repo.

## Manta Sim for 2025

**What it can do now.** Their legacy engine simulates full 2025 matches. It is headless, seeded and deterministic, in
WPILib metres. A small dumper of ours (in git-excluded `data/sonar/`) runs
it. The dump has, at 10 Hz, robots (pose, carrying
CORAL/ALGAE), every active piece (floor CORAL/ALGAE, the staged REEF ALGAE),
and branch states. It also has every score and miss: time, robot, target,
branch, flight from/to. `scripts/manta_sim_2025_truth.py` maps the sim's
branch index `(level-2)*12 + face*2 + pipe` to FMS letters and rebuilds
TBA-style snapshots, so `reef_gt.py` reads sim and real matches the same way.

Checks on seeds 1–3:
- Every scored L2–L4 has a branch.
- Every scorer stands in front of the face of its letter (193/193).
- Pipe 1 = the counter-clockwise pipe, matching their renderer.

**What it can't do yet: images.** The broadcast-camera renderer with truth
export (which made our 2026 sim matches) is 2026-only: its field, camera rig and truth manifest are
REBUILT's. The legacy meshes only render through the interactive app
(driver/side/orbit cameras). Two routes to 2025 training video:

1. **Ask 3128 to add a 2025 mode to the broadcast preview.** Hand them our 2025
   camera poses (main + two REEF close-ups, from the 2025hop / 2025gal
   calibrations) and the truth fields we need: per frame, robots, pieces and
   branch states; per score, robot / branch / level / time. This is the
   cleanest route, and it's their code.
2. **A local harness of ours** (git-excluded, like the 2026 render chain):
   drive the legacy engine and legacy meshes from those camera poses in
   headless Chrome, and save frames next to the truth dump.

**Status (Dec 11): route 2 is built and is what we use until 3128 adds route 1.**
The harness films the legacy engine through our exact 2025hop calibrations
(main + both REEF cams, our measured k1 lens distortion applied) into the
real 1920x1080 composite layout, at 30 fps on the 3090 (about 8.6 min per
match). Next to each video it writes per-frame truth: 3D poses, per-piece ID
masks, branch states, and every score/miss with its robot, branch and time.
Checks: frame count = truth count; projected truth vs ID-mask centroid has a
median under 1.4 px (unoccluded coral marks 0.2-0.5 px); a sim frame blended
over real 2025hop footage lines up structure for structure.
Post-processing is ours: `scripts/sim2025_film_post.py` (cams / compose /
check). The harness that imports their code stays in git-excluded
`data/sonar/`, and its renders are never published.

**Sim limits to keep in mind:**
- AI robots line up exactly on a face's centre line, so which pipe they pick
  is arbitrary. Real robots align to a pipe, and the sim can't teach that cue.
- Scoring is a short "flight", not a mechanism placing the piece.
- Robots and pieces are stylised, so there is a domain gap.

The truth-only dumps are already useful without images: they can test the
when/who logic. Feed it the sim's robot paths and branch-fill times with
realistic noise, dropouts and hidden faces, then measure attribution.

## Appearance: colour does most of the work

On real 2025 frames (gal, casd, cafr), as Nick described:
- **ALGAE**, a large turquoise ball: a clean, round HSV blob with hue ≈ 90
  (OpenCV) at every event checked. The confounders are teal volunteer shirts
  at Champs, which are off the carpet and not round.
- **CORAL**, a bright white PVC tube (low saturation, high value): crisp on the
  REEF, and the purple branches don't trigger it. On the carpet, light glare
  (big patches at cafr), AprilTag borders and white robot parts trigger too.
  Floor CORAL needs size/shape gating from the calibration (a known tube size
  at that floor position) or a learned detector.

**Proof of concept** (`2025hop_qm2`): the white-pixel fraction inside each
projected slot box, with no training, scored against TBA:

| Snapshot | Camera | Slots right |
|---|---|---|
| End of AUTO (t = 25 s, robots disabled) | main | 36/36 |
| End of AUTO | blue REEF cam | 18/18 |
| End of AUTO | red REEF cam | 18/18 |
| End of match (t = 166 s) | main | 32/36 |

The 4 end-of-match misses are false "full" readings: L4 CORAL on neighbouring
or back faces stick up into a front slot's box from the elevated main camera.
Fixes: front-to-back occlusion order of slot boxes, a vote across cameras, and
a classifier trained on TBA labels.

## Camera coverage of the REEF (2025hop calibrations)

Faces seen head-on (facing > 0.25) by at least one camera: **8 of 12 (48/72
slots)**.

| REEF | A/B | C/D | E/F | G/H | I/J | K/L |
|---|---|---|---|---|---|---|
| blue | – | main | main + reef cam | main + reef cam | reef cam | – |
| red | – | – | reef cam | main + reef cam | main + reef cam | main |

## Pipeline plan

**0. Calibrate** each event: main + two REEF close-ups. Near the end of the match
the broadcast narrows the REEF panels and adds a climb (barge) camera between
them (about 0:15-0:19 left; 0:19 at Hopper). Detect that layout per frame
rather than assuming a clock time; the narrowed REEF panels are re-crops of
the same cameras, so a similarity registration to the normal view maps them
back onto the main calibration.

**1. When: per-branch fill times.** Read every visible slot every frame
(colour baseline now, classifier later) and smooth each branch with a
near-monotonic HMM (CORAL rarely leaves). The fill time is when the branch
turns full. TBA's two snapshots pin the answer: a branch full at the end must
fill once (twice if knocked off and re-scored), and a branch empty at the end
must not stay full. Training labels for the classifier come free from those
snapshots: ~70k crops across ~1000 matches.

**2. Who: the robot at that face at that time.** Use our robot tracking near
the face, the robot's position and dwell, and its lateral offset (which pipe it
lined up on). Hidden faces (A/B and one neighbour) aren't read directly. TBA
says which of their branches filled; assign those fills to the robots' visits
to that face, in order. The level comes from what is visible (L4 tubes over the
top) and from the set TBA leaves unexplained.

**3. ALGAE.**
- *Processor:* a robot at the PROCESSOR (blue on the scoring-table wall, red on
  the far wall), and a turquoise ball disappearing into the slot.
- *Net:* a turquoise ball arcing over the BARGE (adapt
  `airborne_ball_tracker`).
- *Removing ALGAE from the REEF:* the 12 staged REEF ALGAE sit at known slots
  between branch pairs, so a turquoise blob there can be tracked until it goes.
- TBA `netAlgaeCount` / `wallAlgaeCount` constrain the totals.

**4. Ground pieces.** Turquoise blobs (ALGAE) and gated white tubes (CORAL),
later a 2-class YOLO, feeding the existing `FieldPieceTracker`
(`web/field/piece_tracker.py`, already built detector-agnostic for 2027).
Project the box bottom-centre at z ≈ 0.06 m for lying CORAL and the ball
centre at z ≈ 0.21 m for ALGAE. Known starting positions are a free check:
3 CORAL-on-ALGAE marks per alliance, and 6 ALGAE staged per REEF.

**5. Evaluation.**
- Branch state at the two TBA snapshots.
- Fill times and robot attribution against Manta Sim truth (exact), once sim
  video exists.
- Per-robot level counts against 3128's rows (test only), once unlocked.

## Suggested order

1. Calibrate 2025gal (the same Champs feed as 2025hop).
2. Per-frame slot reads plus the TBA-constrained HMM on 2025hop_qm2 and
   2025gal, giving branch fill times.
3. Attribution to robots, tested on Manta Sim truth (noised) now, and on sim
   video once the 2025 broadcast render exists.
4. ALGAE scoring, then ground pieces.
