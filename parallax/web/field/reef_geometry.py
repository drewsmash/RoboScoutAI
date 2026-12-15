"""2025 REEFSCAPE REEF geometry: where every CORAL slot is in the field frame.

Built from the WPILib tag layout (one tag centred on each REEF face) plus the
manual's dimensions (§5.3, V4):

* REEF faces: tag yaw is the outward face normal. Blue A/B faces its own wall
  (tag 18, yaw 180); red A/B faces its own wall (tag 7, yaw 0). Faces then go
  COUNTER-CLOCKWISE from above, +60 degrees each: blue 18,17,22,21,20,19 and red
  7,8,9,10,11,6 carry A/B, C/D, E/F, G/H, I/J, K/L (manual Figure 5-8).
* Two pipes per face, 33 cm apart centre to centre. The first letter of a pair
  is on the LEFT of someone standing outside the face looking at it.
* Branch tips: L2 0.81 m, L3 1.21 m, L4 1.83 m above the carpet. L2/L3 angle up
  35 degrees and outward with tips inset 41 mm from the base face; L4 is
  vertical with its tip inset 29 mm.
* L1 trough: front edge 0.46 m off the carpet, along the base face.
* CORAL: 11 7/8 in long, 4.5 in outer diameter.

A scored CORAL does not sit exactly on its branch axis: its 4 in bore is much
wider than the 1.66 in pipe, so it rests tilted. ``CoralSlot.coral_axis`` and
``coral_center`` give the resting pose. An L4 CORAL slides down the vertical
pipe top until its lower end meets the bend (1.42-1.58 m) and hangs from the
pipe tip: tilted 19 degrees outward (top away from the REEF, along the face
normal), centre 16 cm back from the tip along that axis and 3 cm outward, so
its top rim is at the tip and its lower end at ~1.55 m. Fitted to where the
white CORAL actually is in 2025hop qm1-4 frames (end of AUTO, end of match,
teleop; moment endpoints of the segmented CORAL in all three cameras,
jointly with small per-camera pose corrections anchored on the measured L4
pipe tops; scripts/reef_events.py CAMERA_CORRECTIONS), leave-one-match-out
tilt 18.8-22.0 degrees, centre 0.158-0.162 m, outward 3-4 cm. L2/L3 CORAL
stay on the 35 degree branch axis with the centre 10 cm back from the tip
(the same fit put them at 9.8 / 9.6 cm). The image crops built from it are
padded, and they are meant for an occupancy classifier, not for measuring.

Pure: NumPy only. Projection goes through CameraCalibration.project_checked.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np

IN = 0.0254
PIPE_HALF_SPACING_M = 13 * IN / 2          # 1 ft 1 in centre to centre
TIP_Z_M = {"L2": 0.81, "L3": 1.21, "L4": 1.83}
TIP_INSET_M = {"L2": 0.041, "L3": 0.041, "L4": 0.029}
BRANCH_ELEV_DEG = {"L2": 35.0, "L3": 35.0, "L4": 90.0}
TROUGH_RIM_Z_M = 0.46
CORAL_LEN_M = 11.875 * IN
CORAL_OD_M = 4.5 * IN
# Resting pose (see the module docstring): tilt from the branch axis, toward
# the lean direction in the face frame (0 = outward along the face normal,
# +90 = the face's left, 180 = inward); how far the CORAL's centre sits back
# from the branch tip along its resting axis; and how far it sits out from
# the pipe, horizontally along the face normal.
CORAL_REST_TILT_DEG = {"L2": 0.0, "L3": 0.0, "L4": 19.0}
CORAL_REST_LEAN_DEG = {"L2": 0.0, "L3": 0.0, "L4": 0.0}
CORAL_CENTER_BACK_M = {"L2": 0.10, "L3": 0.10, "L4": 0.16}
CORAL_REST_OUT_M = {"L2": 0.0, "L3": 0.0, "L4": 0.03}
FACE_WIDTH_M = 0.96                        # hexagon side at the tag apothem (~0.832 m)

# Face order A/B, C/D, ... (counter-clockwise from the alliance's own wall).
REEF_FACE_TAGS = {"blue": (18, 17, 22, 21, 20, 19), "red": (7, 8, 9, 10, 11, 6)}
BRANCH_LETTERS = "ABCDEFGHIJKL"
LEVELS = ("L2", "L3", "L4")


def _yaw_from_quat(q) -> float:
    w, x, y, z = (float(v) for v in q)
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


@dataclass(frozen=True)
class ReefFace:
    alliance: str            # REEF owner
    letters: str             # e.g. "AB"
    tag_id: int
    center: np.ndarray       # (3,) tag centre on the base face
    normal: np.ndarray       # (3,) outward, horizontal

    @property
    def left(self) -> np.ndarray:
        """Unit vector to the left of someone outside the face looking at it."""
        nx, ny = self.normal[0], self.normal[1]
        return np.array([ny, -nx, 0.0])   # normal rotated 90 degrees clockwise


@dataclass(frozen=True)
class CoralSlot:
    alliance: str
    branch: str              # "A".."L"
    level: str               # "L2" / "L3" / "L4"
    tag_id: int
    tip: np.ndarray          # (3,) branch tip
    axis: np.ndarray         # (3,) unit, along the branch toward the tip
    normal: np.ndarray       # (3,) the face's outward normal

    @property
    def key(self) -> str:
        return f"{self.alliance}_{self.branch}{self.level}"

    def coral_axis(self) -> np.ndarray:
        """Unit axis of the CORAL resting on this branch (toward the tip end):
        ``axis`` tilted CORAL_REST_TILT_DEG toward CORAL_REST_LEAN_DEG."""
        tilt = np.radians(CORAL_REST_TILT_DEG.get(self.level, 0.0))
        if not tilt:
            return self.axis
        lean = np.radians(CORAL_REST_LEAN_DEG.get(self.level, 0.0))
        n = self.normal
        d = np.cos(lean) * n + np.sin(lean) * np.array([n[1], -n[0], 0.0])
        d = d - self.axis * (d @ self.axis)
        d /= np.linalg.norm(d)
        a = np.cos(tilt) * self.axis + np.sin(tilt) * d
        return a / np.linalg.norm(a)

    def coral_center(self) -> np.ndarray:
        return (self.tip - self.coral_axis() * CORAL_CENTER_BACK_M[self.level]
                + self.normal * CORAL_REST_OUT_M.get(self.level, 0.0))

    def coral_points(self, n: int = 8) -> np.ndarray:
        """(2n, 3) points on the two end rims of the resting CORAL cylinder."""
        c = self.coral_center()
        a = self.coral_axis()
        ref = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(a, ref)
        u /= np.linalg.norm(u)
        v = np.cross(a, u)
        th = np.linspace(0, 2 * np.pi, n, endpoint=False)
        rim = (np.outer(np.cos(th), u) + np.outer(np.sin(th), v)) * (CORAL_OD_M / 2)
        half = a * (CORAL_LEN_M / 2)
        return np.vstack([c + half + rim, c - half + rim])


@dataclass(frozen=True)
class TroughZone:
    alliance: str
    letters: str
    tag_id: int
    corners: np.ndarray      # (8, 3) box along the face at the trough


def reef_faces(field) -> list:
    """The 12 REEF faces (6 per alliance) from a 2025 FieldModel."""
    faces = []
    for alliance, tags in REEF_FACE_TAGS.items():
        for i, tid in enumerate(tags):
            t = np.asarray(field.tag_translation(tid), float)
            yaw = _yaw_from_quat(field.tag_quaternion(tid))
            normal = np.array([np.cos(yaw), np.sin(yaw), 0.0])
            faces.append(ReefFace(alliance, BRANCH_LETTERS[2 * i:2 * i + 2], tid, t, normal))
    return faces


def coral_slots(field, levels: Iterable[str] = LEVELS) -> list:
    """Every L2-L4 CORAL slot: 2 REEFs x 12 branches x 3 levels = 72."""
    out = []
    for f in reef_faces(field):
        for letter, side in zip(f.letters, (+1.0, -1.0)):
            for lv in levels:
                xy = f.center - f.normal * TIP_INSET_M[lv] + f.left * side * PIPE_HALF_SPACING_M
                tip = np.array([xy[0], xy[1], TIP_Z_M[lv]])
                el = np.radians(BRANCH_ELEV_DEG[lv])
                axis = f.normal * np.cos(el) + np.array([0.0, 0.0, np.sin(el)])
                axis /= np.linalg.norm(axis)
                out.append(CoralSlot(f.alliance, letter, lv, f.tag_id, tip, axis, f.normal))
    return out


def trough_zones(field, depth_m: float = 0.22, z_lo: float = 0.30,
                 z_hi: float = TROUGH_RIM_Z_M + 0.12) -> list:
    """One box per REEF face where L1 CORAL lies: the full face width, from the
    base face inward ``depth_m``, between ``z_lo`` and ``z_hi``."""
    zones = []
    for f in reef_faces(field):
        half = f.left * (FACE_WIDTH_M / 2)
        front = f.center
        back = f.center - f.normal * depth_m
        base = [front + half, front - half, back - half, back + half]
        corners = np.array([[p[0], p[1], z] for z in (z_lo, z_hi) for p in base])
        zones.append(TroughZone(f.alliance, f.letters, f.tag_id, corners))
    return zones


def camera_position(calib) -> Optional[np.ndarray]:
    """Camera centre in field metres (pose modes only)."""
    if calib.rvec is None or calib.tvec is None:
        return None
    import cv2
    R, _ = cv2.Rodrigues(np.asarray(calib.rvec, float))
    return (-R.T @ np.asarray(calib.tvec, float).reshape(3)).reshape(3)


def facing(slot_or_face, cam_pos: np.ndarray) -> float:
    """cos of the angle between the face normal and the direction to the camera
    (horizontal). > 0: the camera is on the slot's side of the REEF."""
    c = getattr(slot_or_face, "tip", None)
    if c is None:
        c = slot_or_face.center
    d = np.asarray(cam_pos, float)[:2] - np.asarray(c, float)[:2]
    n = np.asarray(slot_or_face.normal, float)[:2]
    return float(d @ n / (np.linalg.norm(d) * np.linalg.norm(n) + 1e-9))


def image_box(calib, points: np.ndarray, pad_px: float = 4.0):
    """Padded (x0, y0, x1, y1) of the projected points in calibration-image
    pixels, or None if any point is not visible."""
    uv, ok = calib.project_checked(points, margin_px=pad_px)
    if not ok.all():
        return None
    x0, y0 = uv.min(axis=0) - pad_px
    x1, y1 = uv.max(axis=0) + pad_px
    return (float(x0), float(y0), float(x1), float(y1))
