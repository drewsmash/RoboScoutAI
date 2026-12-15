# 2027 Kickoff-Day Retraining Runbook — Field Keypoint Auto-Calibrator

Each FRC season introduces a new field layout and AprilTag map, while robot chassis and red/blue bumpers stay visually consistent. Here is what carries over automatically to 2027 vs. what gets retrained on Kickoff Day (~2.5 hrs, ~\$2–\$4 on RunPod).

## What Carries Over Directly to 2027 (Zero Retraining Needed on Day 1)
1. **S4 v2 Robot Re-ID Embedder** (`data/teacher/models/s4_embedder.pt`): Already trained across 3 seasons (2024/2025/2026) and validated on unseen seasons (`2025hop_qm2`). Works out-of-the-box on 2027 robots.
2. **Unified 1280px Multi-View Robot + Bumper Detector** (`det_v4`): `robot`, `blue_bumper`, and `red_bumper` generalize across seasons (verified on unseen 2025 footage with no collapse). Only retrain/add a class later if you want to detect the new 2027 game piece.

## What Must Be Retrained for 2027: Field Keypoint Auto-Calibrator (`field_keypoints_2027.pt`)

The pipeline is **season-routed automatically**:
- [web/field/auto_calibrate.py](../web/field/auto_calibrate.py) automatically looks up `data/teacher/models/field_keypoints_<year>.pt` based on `cfg.field_season`.
- [web/field/keypoints_2026.py](../web/field/keypoints_2026.py) (`keypoints_for_season(season)`) automatically derives all `N` AprilTag centers + outward normals from `data/field/<season>.json` plus the 7 carpet perimeter/midline corners (and any optional structural corners in `data/field/<season>_extra_keypoints.json`).

---

### Step 1 — Kickoff Day Assets (~15 min)
1. **WPILib AprilTag Layout JSON:** Copy `2027-<game>-welded.json` from `wpilibsuite/allwpilib` into `data/field/2027-<game>-welded.json` and register the season in `web/field/season.py`.
2. *(Optional)* Add 8–16 prominent 3D structural corners (e.g. major scoring structure base/top corners) to `data/field/2027-<game>-welded_extra_keypoints.json`:
   ```json
   {
     "keypoints": [
       {"name": "blue_struct_base_bl", "kind": "structure", "x": 4.0, "y": 3.4, "z": 0.0}
     ]
   }
   ```
   *(Even with zero extra structural points, all `N` AprilTag centers + 7 carpet landmarks already give 30–40 full-field 3D keypoints on Day 1.)*
3. **2027 3D Field Scene for Blender:** Grab AdvantageScope's `Field3d_2027*.glb` (usually released within 24–48 hrs of Kickoff) or convert the official FIRST `.step` CAD to `.glb` / `.blend` (in Blender 4.5 LTS, centered at `(L/2, W/2, 0)` with WPILib axes, placing the 2027 tag36h11 images via `scene_fixes.place_apriltags(layout_path=...)`). Reuse `scripts/blender/lighting_presets.py` (all 7 arena lighting presets) + `surface_materials.py` as-is.

### Step 2 — Day 1 Zero-Shot Synthetic Render + Training on RunPod (~2.5 hrs, ~\$2.00)
1. Provision a 48 GB OptiX-capable RunPod GPU (RTX 6000 Ada or L40S, `\$0.74–\$0.79/hr`):
   ```bash
   .venv/bin/python scripts/runpod_train.py up --tag calib_kp_2027 \
     --gpu "NVIDIA RTX 6000 Ada Generation,NVIDIA L40S" --cloud COMMUNITY --volume 100
   ```
2. Render **12,000 randomized 2027 views** in **Blender 4.5 LTS + OptiX** (3 parallel workers, ~100 frames/min → ~2 hrs):
   - Uses `scripts/calib_kp/render_synth.py` pointed at the 2027 `.blend` and `2027-<game>-welded.json`.
   - Note: Always use **Blender 4.5 LTS** (not 5.3+) on RunPod hosts running NVIDIA driver 550.x so Cycles OptiX hardware ray-tracing works at full speed.
3. Train Stage 1 zero-shot `FieldKeypointNet` (`ConvNeXt-S` + FPN + DSNT, 25 epochs, ~45 min):
   - **Pro tip:** Warm-start the ConvNeXt-S backbone + FPN weights from `data/teacher/models/field_keypoints_2026.pt` (skipping only the final `hm_head` conv if `K_2027 != 55`) for faster sim-to-real transfer.
4. Slim EMA weights to fp16 (`~105 MB`), pull to `data/teacher/models/field_keypoints_2027.pt`, and **terminate the RunPod pod**:
   ```bash
   .venv/bin/python scripts/runpod_train.py terminate --tag calib_kp_2027
   ```
   → **Day 1 result:** Zero-click auto-calibration works on Week 1 2027 events at ~15–25 cm zero-shot (even when 0–2 AprilTags decode).

### Step 3 — Week 1 Sim-to-Real Fine-Tune (~45 min, ~\$0.60)
Once 4–6 Week 1 2027 events have verified calibrations in `web/uploads/` and local videos in `data/test_footage/`:
1. Run `scripts/calib_kp/build_real_val.py` on those Week 1 2027 events (holding out half as unseen real TEST venues and half as VAL venues).
2. Run a 10-epoch Stage 2 sim-to-real fine-tune (`--init-ckpt v1_zeroshot/best.pt --mix-real-val --lr 1e-4`), mixing the real VAL venues with the 12,000 synthetic renders.
3. Verify on the held-out unseen 2027 TEST venues (`<10–15 cm` main median ground error), overwrite `data/teacher/models/field_keypoints_2027.pt`, and terminate the pod.

### Estimated Total 2027 Season Cost
- **Day 1 Zero-Shot (Render + Stage 1):** ~\$2.00 – \$2.50
- **Week 1 Sim-to-Real (Stage 2):** ~\$0.60
- **Total:** **~\$3.00** (and `auto_calibrate.py` picks up `field_keypoints_2027.pt` automatically with zero code edits!).
