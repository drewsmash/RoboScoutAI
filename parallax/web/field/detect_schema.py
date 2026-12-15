"""Name-driven normalization for detector outputs."""
from __future__ import annotations

import numpy as np


class DetectionSchema:
    def __init__(self, names, robot_class_color, fuel_class=None, hub_class=None):
        self.names = dict(names)
        self.robot_class_color = dict(robot_class_color)
        self.fuel_class = fuel_class
        self.hub_class = hub_class

    @classmethod
    def from_names(cls, names):
        normalized = {int(class_id): str(name) for class_id, name in names.items()}
        robot_class_color = {}
        fuel_class = None
        hub_class = None
        for class_id, raw_name in normalized.items():
            name = raw_name.strip().lower().replace(" ", "_").replace("-", "_")
            if name == "red_bumper":
                robot_class_color[class_id] = "red"
            elif name == "blue_bumper":
                robot_class_color[class_id] = "blue"
            elif name == "robot":
                robot_class_color[class_id] = None
            elif name in {"fuel", "fuel_ball"}:
                fuel_class = class_id
            elif name in {"hub", "hub_opening"}:
                hub_class = class_id
        return cls(normalized, robot_class_color, fuel_class, hub_class)

    @property
    def is_unified(self) -> bool:
        """True when one model predicts both colored bumpers and whole robots."""
        colors = set(self.robot_class_color.values())
        return ("blue" in colors or "red" in colors) and (None in colors)

    def split(self, detections):
        robots = []
        balls = []
        hubs = []
        for i in range(len(detections)):
            class_id = int(detections.class_id[i])
            box = tuple(float(v) for v in detections.xyxy[i])
            confidence = float(detections.confidence[i])
            if class_id in self.robot_class_color:
                robots.append((box, self.robot_class_color[class_id], confidence))
            elif class_id == self.fuel_class:
                balls.append(box)
            elif class_id == self.hub_class:
                hubs.append(box)
        return robots, balls, hubs

    def split_unified(self, detections):
        """Split a unified 5-class detector's outputs without conflating
        bumper boxes (which must be expanded upward) and whole-robot boxes
        (which already cover the full robot).

        Returns ``(bumpers, whole_robots, balls, hubs)``:
        - ``bumpers``: ``[(box_xyxy, 'blue'|'red', conf), ...]``
        - ``whole_robots``: ``[(box_xyxy, conf), ...]``
        - ``balls``: ``[box_xyxy, ...]``
        - ``hubs``: ``[box_xyxy, ...]``
        """
        bumpers = []
        whole_robots = []
        balls = []
        hubs = []
        for i in range(len(detections)):
            class_id = int(detections.class_id[i])
            box = tuple(float(v) for v in detections.xyxy[i])
            confidence = (
                float(detections.confidence[i])
                if detections.confidence is not None
                else 1.0
            )
            if class_id in self.robot_class_color:
                color = self.robot_class_color[class_id]
                if color is None:
                    whole_robots.append((box, confidence))
                else:
                    bumpers.append((box, color, confidence))
            elif class_id == self.fuel_class:
                balls.append(box)
            elif class_id == self.hub_class:
                hubs.append(box)
        return bumpers, whole_robots, balls, hubs


def plausible_bumper_box(box, min_width_height_ratio=0.5):
    """Return whether a detection has a physically plausible bumper shape."""
    x1, y1, x2, y2 = (float(v) for v in box)
    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)
    return height > 0.0 and width / height >= float(min_width_height_ratio)


def bumper_admissible(box, whole_robot_boxes, min_width_height_ratio=0.5,
                      corrob_ios=0.5):
    """Whether a bumper detection may become a robot candidate.

    A plausibly-shaped bumper always qualifies. A sliver that fails the shape
    check (e.g. a ball-occluded bumper fragment) is admitted only when a
    whole-robot detection overlaps it — two-detector agreement is itself the
    plausibility evidence the shape check was standing in for.
    """
    if plausible_bumper_box(box, min_width_height_ratio):
        return True
    return any(box_ios(box, wb) >= corrob_ios for wb in whole_robot_boxes)


def expand_bumper_to_robot(box, frame_shape, factor=3.0):
    """Grow a bumper box upward while preserving its footprint and bottom edge."""
    x1, y1, x2, y2 = (float(v) for v in box)
    height = max(0.0, y2 - y1)
    return x1, max(0.0, y2 - height * float(factor)), x2, y2


def box_ios(a, b):
    """Intersection-over-smaller of two xyxy boxes (0.0–1.0).

    IoS, not IoU: a small box fully inside a large one scores 1.0, which is what
    we want when asking "is this whole-robot box already covered by a bumper box?"
    """
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    smaller = min(area_a, area_b)
    if smaller <= 0.0:
        return 0.0
    return inter / smaller


def box_coverage(box, occluder):
    """Fraction of ``box`` covered by ``occluder`` (0.0-1.0).

    Unlike IoS, the denominator is always the candidate box. This lets a person
    veto a person-shaped robot candidate without rejecting a larger real robot
    just because a person occupies a small part of it.
    """
    x1, y1, x2, y2 = (float(v) for v in box)
    ox1, oy1, ox2, oy2 = (float(v) for v in occluder)
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if area <= 0.0:
        return 0.0
    ix1, iy1 = max(x1, ox1), max(y1, oy1)
    ix2, iy2 = min(x2, ox2), min(y2, oy2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return intersection / area


def reject_person_candidates(candidates, person_boxes, coverage_thresh=0.6):
    """Drop candidate tuples whose first element is strongly covered by a person."""
    return [
        candidate
        for candidate in candidates
        if not any(
            box_coverage(candidate[0], person_box) >= coverage_thresh
            for person_box in person_boxes
        )
    ]


def partition_low_conf_movers(robots, conf, motion_probe):
    """Split ``(box, color, confidence)`` detections into evidence tiers:
    (strong, motion_admitted).

    Strong = at/above ``conf``: plain YOLO evidence. Motion-admitted = the
    sub-threshold band kept only because ``motion_probe(box)`` proved pixel
    motion (motion blur is WHY a fast robot's bumper reads low confidence).
    Motion is a SUBORDINATE tier: callers must never let it displace a
    strong hit from a seat/slot. A ``None`` probe (gating disabled, or no
    previous frame yet) admits nothing to the motion tier; a raising probe
    rejects only that detection.
    """
    strong, motion = [], []
    for box, color, confidence in robots:
        if confidence >= conf:
            strong.append((box, color, confidence))
            continue
        if motion_probe is None:
            continue
        try:
            moving = bool(motion_probe(box))
        except Exception:
            moving = False
        if moving:
            motion.append((box, color, confidence))
    return strong, motion


def admit_low_conf_movers(robots, conf, motion_probe):
    """Flat union of :func:`partition_low_conf_movers` tiers (strong first)."""
    strong, motion = partition_low_conf_movers(robots, conf, motion_probe)
    return strong + motion


def dedupe_against(candidates, kept_boxes, ios_thresh, inflate=0.0):
    """Drop ``(box, ...)`` candidate tuples overlapping any kept box.

    Used to keep the motion tier subordinate: a motion-backed candidate
    overlapping anything the YOLO tiers already produced is redundant.
    ``inflate`` grows each kept box by that fraction of its size per side
    before the IoS test — a motion hint ADJACENT to a YOLO robot is usually
    that robot's own spillover (ejected balls, blur trail), not a new robot.
    """
    kept = []
    for kb in kept_boxes:
        if inflate:
            dx = (kb[2] - kb[0]) * inflate
            dy = (kb[3] - kb[1]) * inflate
            kb = (kb[0] - dx, kb[1] - dy, kb[2] + dx, kb[3] + dy)
        kept.append(kb)
    out = []
    for cand in candidates:
        if any(box_ios(cand[0], kb) > ios_thresh for kb in kept):
            continue
        out.append(cand)
    return out


def motion_diff(prev_gray, cur_gray, exclude_boxes=()):
    """Absolute grayscale frame difference with non-robot motion zeroed.

    Motion is robot evidence only when it is the ROBOT moving. Person and
    ball detections are the two known innocent movers (a ref striding past
    the bump lit up the raw diff and admitted static equipment as a robot);
    their regions are zeroed so downstream energy/blob scoring attributes
    only residual motion to the candidate.
    """
    diff = np.abs(
        cur_gray.astype(np.int16) - prev_gray.astype(np.int16)
    ).astype(np.uint8)
    h, w = diff.shape[:2]
    for box in exclude_boxes:
        x1 = max(0, int(box[0]))
        y1 = max(0, int(box[1]))
        x2 = min(w, int(box[2]))
        y2 = min(h, int(box[3]))
        if x2 > x1 and y2 > y1:
            diff[y1:y2, x1:x2] = 0
    return diff


def diff_box_energy(diff, box):
    """Mean of a (possibly exclusion-masked) diff inside ``box``, /255."""
    h, w = diff.shape[:2]
    x1 = max(0, int(box[0]))
    y1 = max(0, int(box[1]))
    x2 = min(w, int(box[2]))
    y2 = min(h, int(box[3]))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return float(diff[y1:y2, x1:x2].mean()) / 255.0


def motion_blob_boxes(prev_gray, cur_gray, diff_thresh=25, min_side_px=48,
                      max_area_frac=0.25, max_aspect=4.0, dilate_px=6,
                      exclude_boxes=()):
    """Detector-independent robot candidates from frame differencing.

    Fixed cameras make the absdiff of consecutive tracked frames a direct
    motion map; a fast robot YOLO whiffs on (motion blur, dark bumpers) is
    still a fat bright blob here — the blur widens it. Returns (x1,y1,x2,y2)
    component boxes filtered to robot-plausible sizes: ``min_side_px`` drops
    balls (even dilation-merged pairs), ``max_area_frac`` drops global light
    changes, ``max_aspect`` drops thin ball-trail streaks. Callers feed these
    into the colorless gap-fill path; field/person/zone filters and the
    tracker's own gates do the rest of the vetting.
    """
    import cv2

    diff = motion_diff(prev_gray, cur_gray, exclude_boxes)
    _thr, mask = cv2.threshold(diff, diff_thresh, 255, cv2.THRESH_BINARY)
    if dilate_px:
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        mask = cv2.dilate(mask, k)
    n, _labels, stats, _cent = cv2.connectedComponentsWithStats(mask, 8)
    frame_area = float(cur_gray.shape[0] * cur_gray.shape[1])
    out = []
    for i in range(1, n):
        x, y, w, h = (int(stats[i][j]) for j in range(4))
        if min(w, h) < min_side_px:
            continue
        if w * h > max_area_frac * frame_area:
            continue
        if max(w, h) > max_aspect * min(w, h):
            continue
        out.append((x, y, x + w, y + h))
    return out


def reject_ball_pile_candidates(candidates, ball_boxes, coverage_thresh=0.5):
    """Drop COLORLESS candidates whose box is mostly covered by ball boxes.

    The whole-robot detector fires on dense ball piles. A candidate without
    bumper evidence whose area is >= ``coverage_thresh`` covered by ball
    detections is a pile, not a robot. Bumper-colored candidates are exempt
    — robots legitimately carry and eject balls. Ball boxes rarely overlap,
    so summed clipped areas approximate the union.
    """
    out = []
    for cand in candidates:
        box, color = cand[0], cand[1]
        if color != "unknown":
            out.append(cand)
            continue
        x1, y1, x2, y2 = box
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if area <= 0:
            continue
        covered = 0.0
        for bx1, by1, bx2, by2 in ball_boxes:
            ix = max(0.0, min(x2, bx2) - max(x1, bx1))
            iy = max(0.0, min(y2, by2) - max(y1, by1))
            covered += ix * iy
        if covered / area >= coverage_thresh:
            continue
        out.append(cand)
    return out


def blob_window_open(elapsed_s, window_s):
    """Is motion-blob seeding allowed ``elapsed_s`` into the active period?

    Blob candidates exist to catch the auto-start sprint a detector whiffs
    on; match-long admission tripled roster churn on qm11. ``window_s <= 0``
    disables the scope (always open); an unknown elapsed time is closed —
    blobs are a privilege of the well-understood opening seconds.
    """
    if window_s <= 0:
        return True
    return elapsed_s is not None and elapsed_s <= window_s


def merge_colorless_candidates(whole_boxes, motion_boxes, ios_thresh):
    """Union whole-robot detections with motion blobs, motion deduped last.

    A robot both YOLO and the diff see must contribute ONE colorless
    candidate; a blob is added only when it overlaps nothing already kept
    (max IoS <= ``ios_thresh``)."""
    out = list(whole_boxes)
    for mb in motion_boxes:
        if all(box_ios(mb, wb) <= ios_thresh for wb in out):
            out.append(tuple(mb))
    return out


def dedupe_seed_robots(bumper_robots, ios_thresh):
    """Drop later bumper-derived robots overlapping an earlier kept one.

    YOLO NMS is per-class, so one blurred bumper read as BOTH red and blue
    survives as two near-identical boxes — which would seed duplicate SAM
    objects. Detections arrive confidence-sorted; keeping the first entry
    keeps the stronger read, whatever its color. Two real robots can never
    overlap above a sane ios_thresh.
    """
    kept = []
    for box, color in ((item[0], item[1]) for item in bumper_robots):
        if any(box_ios(box, kb) > ios_thresh for kb, _kc in kept):
            continue
        kept.append((box, color))
    return kept


def coalesce_spanning_bumpers(bumpers, child_coverage=0.70):
    """Collapse split L-shaped bumper faces covered by one spanning bumper.

    NMS-free unified detectors (YOLO26 / RT-DETR) frequently emit two high-conf
    per-face boxes (front + side of a close robot's bumper) alongside a slightly
    lower-conf full-bumper box spanning both. Plain confidence-order dedupe
    keeps the two non-overlapping halves and drops the spanning box, splitting
    one physical robot into two detections ~0.7 m apart.

    When a same-color bumper covers >= 2 smaller bumpers (each >= ``child_coverage``
    covered by the spanner), replace those fragments with the spanning box using
    ``max(confidence)`` across the merged group. Standalone low-conf boxes are
    untouched (their confidence is not boosted).
    """
    n = len(bumpers)
    if n < 3:
        return list(bumpers)
    order = sorted(
        range(n),
        key=lambda i: max(0.0, bumpers[i][0][2] - bumpers[i][0][0])
        * max(0.0, bumpers[i][0][3] - bumpers[i][0][1]),
        reverse=True,
    )
    absorbed: set[int] = set()
    replacements: dict[int, tuple] = {}
    for i in order:
        if i in absorbed:
            continue
        bi, ci, cfi = bumpers[i]
        children = []
        for j in range(n):
            if j == i or j in absorbed:
                continue
            bj, cj, _cfj = bumpers[j]
            if cj != ci:
                continue
            if box_coverage(bj, bi) >= child_coverage:
                children.append(j)
        if len(children) >= 2:
            best_cf = max([cfi] + [bumpers[j][2] for j in children])
            for j in children:
                absorbed.add(j)
            replacements[i] = (bi, ci, best_cf)
    out = [
        replacements.get(i, bumpers[i])
        for i in range(n)
        if i not in absorbed
    ]
    out.sort(key=lambda x: x[2], reverse=True)
    return out


def anchor_bumpers_to_whole_robots(
    bumpers,
    whole_robots,
    bumper_coverage=0.65,
    max_whole_aspect=2.2,
):
    """Anchor bumper detections onto covering whole-robot boxes from a unified
    5-class detector.

    ``bumpers``: ``[(box, color, conf), ...]`` (already spanning-coalesced).
    ``whole_robots``: ``[(box, conf), ...]``.

    When a single whole-robot box ``W`` (aspect ``w/h <= max_whole_aspect``)
    covers one or more same-color bumpers (``box_coverage(bumper, W) >=
    bumper_coverage``), all same-color bumper faces inside ``W`` coalesce into
    ONE colored robot box using ``union(W, those bumpers)`` — preventing split
    L-shaped bumper faces from spawning duplicate tracks while also giving the
    true robot extent instead of a heuristic 3x vertical expansion.

    Returns ``(anchored_robots, remaining_bumpers, remaining_wholes)`` where:
    - ``anchored_robots``: ``[(box, color, conf), ...]`` (already full-robot boxes)
    - ``remaining_bumpers``: ``[(box, color, conf), ...]`` (need normal expansion)
    - ``remaining_wholes``: ``[box, ...]`` (uncolored whole-robot gap fills)
    """
    used_b: set[int] = set()
    used_w: set[int] = set()
    anchored = []
    wholes_sorted = sorted(
        enumerate(whole_robots), key=lambda item: item[1][1], reverse=True
    )
    for wi, (wb, wcf) in wholes_sorted:
        ww = max(0.0, wb[2] - wb[0])
        wh = max(0.0, wb[3] - wb[1])
        if wh <= 0.0 or (ww / wh) > max_whole_aspect:
            continue
        inside = []
        for bi, (bb, bc, bcf) in enumerate(bumpers):
            if bi in used_b:
                continue
            if box_coverage(bb, wb) >= bumper_coverage:
                inside.append((bi, bb, bc, bcf))
        if not inside:
            continue
        inside.sort(key=lambda x: x[3], reverse=True)
        dom_color = inside[0][2]
        same_col = [x for x in inside if x[2] == dom_color]
        x1 = min([wb[0]] + [x[1][0] for x in same_col])
        y1 = min([wb[1]] + [x[1][1] for x in same_col])
        x2 = max([wb[2]] + [x[1][2] for x in same_col])
        y2 = max([wb[3]] + [x[1][3] for x in same_col])
        best_cf = max(wcf, same_col[0][3])
        anchored.append(((float(x1), float(y1), float(x2), float(y2)), dom_color, float(best_cf)))
        for x in same_col:
            used_b.add(x[0])
        used_w.add(wi)

    rem_bumpers = [b for i, b in enumerate(bumpers) if i not in used_b]
    rem_wholes = [wb for i, (wb, _wcf) in enumerate(whole_robots) if i not in used_w]
    return anchored, rem_bumpers, rem_wholes


def merge_robot_detections(bumper_robots, robot_boxes, ios_thresh,
                           union_extent=False):
    """Combine bumper-derived robot boxes with whole-robot gap-fill boxes.

    bumper_robots: list of tuples starting with (box_xyxy, color).
    robot_boxes:   list[box_xyxy], whole-robot (colorless) boxes.
    Returns list[(box_xyxy, color)]: every bumper entry, followed by each
    whole-robot box NOT already covered by any bumper box (max IoS over all
    bumper boxes <= ios_thresh), tagged color="unknown".

    With ``union_extent``, a bumper entry overlapping a whole-robot box
    adopts the UNION geometry (bumper color kept, that whole box consumed):
    a blurred bumper expands to a narrow sliver — a poor SAM prompt — while
    the whole-robot detector knows the true extent.
    """
    bumper_boxes = [item[0] for item in bumper_robots]
    merged = []
    consumed: set[int] = set()
    for box, color in ((item[0], item[1]) for item in bumper_robots):
        if union_extent:
            best_j, best_ios = None, ios_thresh
            for j, fb in enumerate(robot_boxes):
                if j in consumed:
                    continue
                score = box_ios(fb, box)
                if score > best_ios:
                    best_j, best_ios = j, score
            if best_j is not None:
                fb = robot_boxes[best_j]
                consumed.add(best_j)
                box = (min(box[0], fb[0]), min(box[1], fb[1]),
                       max(box[2], fb[2]), max(box[3], fb[3]))
        merged.append((box, color))
    for j, fb in enumerate(robot_boxes):
        if j in consumed:
            continue
        if not bumper_boxes or all(box_ios(fb, bb) <= ios_thresh for bb in bumper_boxes):
            merged.append((fb, "unknown"))
    return merged


def select_gap_fills(bumper_halves, unknown_halves, max_per_half=3,
                     by_territory=True):
    """Pick which unknown gap-fill boxes to seed, capping each field half.

    bumper_halves:  list of "blue"/"red" for the bumper boxes in this frame.
    unknown_halves: list of "blue"/"red"/None for the candidate fills (None =
                    off-field, never selected), in their original order.
    Returns the indices into unknown_halves to keep. A half accepts a fill only
    while its running count (bumpers + already-kept fills) is below max_per_half.

    by_territory=False (job knob alliance_by_territory off): field half is not
    a proxy for alliance (2026 robots cross midfield constantly), so the whole
    field shares ONE quota of 2 * max_per_half (= the 6-robot roster); the
    half labels then only mean on-field (non-None).
    """
    if not by_territory:
        total = sum(1 for h in bumper_halves if h in ("blue", "red"))
        keep = []
        for idx, h in enumerate(unknown_halves):
            if h in ("blue", "red") and total < 2 * max_per_half:
                total += 1
                keep.append(idx)
        return keep
    counts = {"blue": 0, "red": 0}
    for h in bumper_halves:
        if h in counts:
            counts[h] += 1
    keep = []
    for idx, h in enumerate(unknown_halves):
        if h in counts and counts[h] < max_per_half:
            counts[h] += 1
            keep.append(idx)
    return keep


def is_fuel_ball_robot_fp(
    frame,
    box,
    fuel_boxes,
    bumper_boxes=(),
    *,
    fuel_iou_thresh: float = 0.45,
    yellow_frac_thresh: float = 0.25,
) -> bool:
    """Return True when a whole-robot box is actually a foreground yellow fuel ball.

    Corner views bring 2026 REBUILT yellow fuel balls close to the lens (30-60 px),
    where RT-DETR / YOLO whole-robot heads can misclassify an isolated yellow ball
    as class ``robot`` with no bumper. Never vetoes a box corroborated by a red/blue
    bumper; otherwise vetoes when overlapping a ``fuel_ball`` detection or when a
    small square-ish crop is predominantly bright yellow in HSV space.
    """
    x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    bw, bh = x1 - x0, y1 - y0
    if bw <= 0.0 or bh <= 0.0:
        return False
    # Never veto if any red/blue bumper overlaps this robot box.
    for b in bumper_boxes or ():
        ix0, iy0 = max(x0, float(b[0])), max(y0, float(b[1]))
        ix1, iy1 = min(x1, float(b[2])), min(y1, float(b[3]))
        if ix1 > ix0 and iy1 > iy0:
            b_area = max(1.0, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
            if ((ix1 - ix0) * (iy1 - iy0)) / b_area >= 0.35:
                return False
    area = bw * bh
    for f in fuel_boxes or ():
        fx0, fy0, fx1, fy1 = float(f[0]), float(f[1]), float(f[2]), float(f[3])
        ix0, iy0 = max(x0, fx0), max(y0, fy0)
        ix1, iy1 = min(x1, fx1), min(y1, fy1)
        if ix1 > ix0 and iy1 > iy0:
            inter = (ix1 - ix0) * (iy1 - iy0)
            union = area + max(0.0, (fx1 - fx0) * (fy1 - fy0)) - inter
            if union > 0.0 and (inter / union) >= fuel_iou_thresh:
                return True
    if frame is None or getattr(frame, "ndim", 0) != 3 or frame.shape[2] != 3:
        return False
    H, W = frame.shape[:2]
    if bw < 0.20 * W and bh < 0.32 * H and 0.55 <= (bw / max(1.0, bh)) <= 1.8:
        px0, py0 = max(0, int(x0)), max(0, int(y0))
        px1, py1 = min(W, int(x1)), min(H, int(y1))
        patch = frame[py0:py1, px0:px1]
        if patch.size > 0:
            import cv2
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            yfrac = float(
                ((hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 38)
                 & (hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 90)).mean()
            )
            if yfrac > yellow_frac_thresh:
                return True
    return False
