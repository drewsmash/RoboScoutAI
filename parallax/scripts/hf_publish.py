#!/usr/bin/env python3
"""Publish Parallax's trained models (and their training sets) to Hugging Face.

Every model also ships in this repo through Git LFS; Hugging Face is a mirror with model
cards, under the TeamParadox organisation. Each card is docs/hf/<repo>.md and becomes the
Hugging Face repo's README.md.

A repo marked ``hold`` is only published with ``--include-held``. Datasets publish only
allowlisted real footage (see DATASETS); team 3128's sim renders and frames never go out.

    .venv/bin/python scripts/hf_publish.py --list
    .venv/bin/python scripts/hf_publish.py --repo parallax-team-number-reader
    .venv/bin/python scripts/hf_publish.py --all            # every model repo not on hold
    .venv/bin/python scripts/hf_publish.py --dataset        # package + upload every dataset
    .venv/bin/python scripts/hf_publish.py --dataset parallax-bumper-detector --private
    .venv/bin/python scripts/hf_publish.py --collection     # (re)build the "Parallax" collection

Needs a write token for the organisation in HF_TOKEN (read from .env when unset).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[1]
CARDS = REPO / "docs/hf"
ORG = "TeamParadox"
GITHUB = "https://github.com/Paradox2102/frc-vision-scorer"
# Team 3128 (Nick, Dec 11 2026): models WE trained on images their Manta Sim produced may be published.
# Their own assets (the sim scene, .glb/.blend, renders and sim-video frames themselves) never are:
# those stay out of the dataset (PARTNER_RE below) and no HF repo ships them.


def _main_checkout() -> Path:
    """The main checkout (git common dir's parent): untracked data such as data/det_v5 lives there."""
    out = subprocess.run(["git", "rev-parse", "--git-common-dir"], cwd=REPO,
                         capture_output=True, text=True, check=True).stdout.strip()
    common = Path(out)
    return (common if common.is_absolute() else REPO / common).resolve().parent


@dataclass
class HFRepo:
    name: str
    files: List[Tuple[str, str]]  # (source path relative to the repo, path in the HF repo)
    hold: Optional[str] = None
    extra_cards: List[Tuple[str, str]] = field(default_factory=list)  # (docs/hf file, HF path)
    tar_members: Optional[str] = None  # unpack this .tar's members to the HF repo root


MODELS: List[HFRepo] = [
    HFRepo("parallax-frc-judge-gemma4-e4b", [], tar_members="data/teacher/models/frc_judge_e4b_v3.tar"),
    HFRepo("parallax-team-number-reader", [("data/teacher/models/s1_digits.pt", "s1_digits.pt")]),
    HFRepo("parallax-robot-embedder", [("data/teacher/models/s4_embedder.pt", "s4_embedder.pt")],
           extra_cards=[("DINOV3_LICENSE.md", "LICENSE.md")]),
    HFRepo("parallax-bumper-detector", [
        ("runs/train/frc_bumpers_2026cur_v3/weights/best.pt", "frc_bumpers_2026cur_v3.pt"),
        ("runs/train/frc_bumpers_equipment_hardneg/weights/best.pt", "frc_bumpers_equipment_hardneg.pt"),
    ]),
    HFRepo("parallax-field-detector", [
        ("runs/train/hub_zone_yolo26s_2026cur_v2/weights/best.pt", "hub_zone_yolo26s_2026cur_v2.pt"),
    ]),
    HFRepo("parallax-det-v5", [
        ("runs/train/det_v5_yolo26l_1280/weights/best.pt", "det_v5_main_yolo26l.pt"),
        ("runs/train/det_v5_rtdetrl_1024/weights/best.pt", "det_v5_corner_rtdetrl.pt"),
        ("runs/train/det_v5_yolo26l_1280/summary.json", "det_v5_main_summary.json"),
        ("runs/train/det_v5_rtdetrl_1024/summary.json", "det_v5_corner_summary.json"),
    ]),
    HFRepo("parallax-det-v4", [
        ("runs/train/det_v4_yolo26l_synth/weights/best.pt", "det_v4_main_yolo26l_synth.pt"),
        ("runs/train/det_v4_rtdetrl_1024/weights/best.pt", "det_v4_corner_rtdetrl.pt"),
        ("runs/train/det_v4_yolo26l_synth/summary.json", "det_v4_main_summary.json"),
        ("runs/train/det_v4_rtdetrl_1024/summary.json", "det_v4_corner_summary.json"),
    ]),
    HFRepo("parallax-field-keypoints-2026", [
        ("data/teacher/models/field_keypoints_2026.pt", "field_keypoints_2026.pt"),
    ]),
    HFRepo("parallax-fuel-detector", [("models/fuel_yolo26s.pt", "fuel_yolo26s.pt")]),
    HFRepo("parallax-fuel-launch", [("models/fuel_launch_net.pt", "fuel_launch_net.pt")]),
]

# Partner data, never published: Blender renders of team 3128's Manta Sim scene (bl_synth_*) and
# frames of its simulated match videos, which the pipeline loads as fake events (2026manta*,
# 2026sonar*). Matched anywhere in a file name, so harvested frames (mv_2026mantatru_...) count too.
PARTNER_RE = re.compile(r"bl_synth|manta|sonar|sim_qm8", re.IGNORECASE)
# build_det_v5.py names an augmented frame aug_<kind>_<idx>_<first 24 chars of its source's stem>.
AUG_RE = re.compile(r"^aug_(?:comb|occ)_\d{5}_(.+)$")
AUG_SRC_CHARS = 24
# What may be published is an ALLOWLIST; PARTNER_RE above is only a second check. A frame is kept
# only if its source is listed here and passes that source's rule; anything else is left out.
#   event:    the first token after the prefix is a real FRC event we hold broadcast video of.
#   roboflow: a Roboflow Universe export name (rf_frc: roboflow_frc, MIT; bumper_karthik and the
#             Roboflow half of bumper_equip: CC BY 4.0, see the dataset card).
#   reviewed: checked by hand, no event in the name. ch_corner = data/corner_det/harvest_cur, 2026cur
#             corner footage only. bumper_equip_neg_seed_user_negs = 4 hard negatives whose images
#             date from 2026-06-10, months before any partner sim data existed (2026-11-24).
SOURCE_RULES: Tuple[Tuple[str, str], ...] = (
    ("hz_", "event"), ("mv_", "event"), ("mine_main_", "event"),
    ("mine_corner_left_", "event"), ("mine_corner_right_", "event"),
    ("bumper_offpal_", "event"), ("bumper_equip_neg_equipment_", "event"),
    ("bumper_equip_neg_seed_user_negs_", "reviewed"), ("bumper_equip_neg_", "event"),
    ("bumper_equip_", "roboflow"), ("bumper_karthik_", "roboflow"), ("rf_frc_", "roboflow"),
    ("ch_corner_left_", "reviewed"), ("ch_corner_right_", "reviewed"),
)
# Real events only. The simulated ones (2026manta*, 2026sonar*) have location "Sim" in the events
# table; add an event here only after checking it is real broadcast footage.
REAL_EVENTS = frozenset({
    "2025hop", "2026alhu", "2026bcvi", "2026cabl", "2026cascmp", "2026casgv", "2026casnd",
    "2026cass", "2026cc", "2026cur", "2026hiho", "2026hop", "2026incmp", "2026mose", "2026mosl",
    "2026paben", "2026txama", "2026utwv",
})
RF_EXPORT_RE = re.compile(r"_(?:jpg|jpeg|png)\.rf\.[0-9a-f]{32}$")
# Anything that looks like an event key, anywhere in a name and in any case: a year then a letter,
# extended through every following letter and digit. No delimiter is needed (neg2026cur_, x2026newsim),
# and a real key with more glued on (2026cur2, 2026cur2026newsim) becomes a token that is not a real
# event. Every token, lowercased, must be in REAL_EVENTS. A Roboflow export's hash is not searched.
EVENT_TOKEN_RE = re.compile(r"20\d{2}[a-z][a-z0-9]*", re.IGNORECASE)
IMG_EXT = {".jpg", ".jpeg", ".png"}


@dataclass
class HFDataset:
    """A YOLO training set, published as one zip per split. Its card is docs/hf/dataset-<name>.md."""
    name: str
    src: str                                   # folder in the main checkout
    splits: Tuple[Tuple[str, str, str], ...]   # (split, images dir, labels dir), relative to src
    names: Tuple[str, ...]                     # class names in id order
    reviewed: Optional[str] = None             # regex: hand-reviewed names that carry no event key
    det_v5_rules: bool = False                 # SOURCE_RULES + augmentation tracing instead


DATASETS: List[HFDataset] = [
    HFDataset("parallax-det-v5", "data/det_v5",
              (("train", "train/images", "train/labels"), ("val", "val/images", "val/labels")),
              ("fuel_ball", "robot", "hub_opening", "blue_bumper", "red_bumper"), det_v5_rules=True),
    # frc_bumpers_2026cur_v3's set; frc_bumpers_equipment_hardneg's is the same minus neg2026cur_*.
    # neg_seed_user_negs_seed_N: 4 hard negatives whose images date from 2026-06-10, months before
    # any partner sim data existed (2026-11-24).
    HFDataset("parallax-bumper-detector", "data/bumper_hardneg_2026cur",
              (("train", "train/images", "train/labels"), ("val", "valid/images", "valid/labels"),
               ("test", "test/images", "test/labels")),
              ("blue_bumper", "red_bumper"), reviewed=r"^neg_seed_user_negs_seed_\d+$"),
    # hub_zone_yolo26s_2026cur_v2's set. Names with no event are 2026cur qm8/qm10/qm11, our first
    # test footage; the whole set dates from 2026-07-06, months before any partner sim data.
    HFDataset("parallax-field-detector", "data/hub_zone_distill",
              (("train", "images/train", "labels/train"), ("val", "images/val", "labels/val")),
              ("fuel_ball", "robot", "hub_opening"),
              reviewed=r"^(?:bg_)?qm(?:8|10|11)_(?:f\d+|dense_f\d+|bin_overflow_fixed_frame\d+)$"),
]


def _ds_files(ds: HFDataset) -> Tuple[str, ...]:
    """The only files a dataset upload may contain (plus the README card and HF's .gitattributes)."""
    return tuple(f"{split}.zip" for split, _, _ in ds.splits) + ("dataset.yaml", "stats.json")


def _ds_paths(ds: HFDataset) -> Tuple[Path, Path]:
    main = _main_checkout()
    return main / ds.src, main / "data/hf_publish" / ds.name


def _token() -> str:
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        env = REPO / ".env"
        if not env.exists():
            env = _main_checkout() / ".env"
        if env.exists():
            for line in env.read_text().splitlines():
                if line.startswith("HF_TOKEN="):
                    tok = line.split("=", 1)[1].strip().strip("\"'")
    if not tok:
        sys.exit("HF_TOKEN is not set (and not found in .env)")
    return tok


def _git_head() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO,
                          capture_output=True, text=True, check=True).stdout.strip()


def _check_real_file(path: Path) -> None:
    """Refuse LFS pointer files (a clone that skipped this model) and missing files."""
    if not path.exists():
        sys.exit(f"missing: {path}")
    with open(path, "rb") as f:
        head = f.read(64)
    if head.startswith(b"version https://git-lfs"):
        sys.exit(f"{path} is an LFS pointer: run  git lfs pull -I '{path.relative_to(REPO)}' -X ''")


def publish_model(api, spec: HFRepo, dry_run: bool) -> str:
    from huggingface_hub import CommitOperationAdd

    repo_id = f"{ORG}/{spec.name}"
    card = CARDS / f"{spec.name}.md"
    if not card.exists():
        sys.exit(f"missing model card {card}")
    ops = [CommitOperationAdd("README.md", str(card))]
    for src, dst in spec.extra_cards:
        ops.append(CommitOperationAdd(dst, str(CARDS / src)))
    for src, dst in spec.files:
        p = REPO / src
        _check_real_file(p)
        ops.append(CommitOperationAdd(dst, str(p)))
    tmp = None
    if spec.tar_members:
        tar_path = REPO / spec.tar_members
        _check_real_file(tar_path)
        tmp = tempfile.TemporaryDirectory()
        with tarfile.open(tar_path) as tf:
            for m in tf.getmembers():
                if not m.isfile() or "/" in m.name.strip("./"):
                    continue
                tf.extract(m, tmp.name, filter="data")
                ops.append(CommitOperationAdd(m.name, str(Path(tmp.name) / m.name)))
    print(f"{repo_id}: {', '.join(op.path_in_repo for op in ops)}")
    if dry_run:
        return repo_id
    api.create_repo(repo_id, repo_type="model", private=False, exist_ok=True)
    api.create_commit(repo_id, operations=ops, repo_type="model",
                      commit_message=f"Publish from {GITHUB} @ {_git_head()}")
    if tmp:
        tmp.cleanup()
    print(f"  -> https://huggingface.co/{repo_id}")
    return repo_id


def _name_events(stem: str) -> List[str]:
    """Every event-like token in a name (for a Roboflow export, only in the part before .rf.<hash>)."""
    m = RF_EXPORT_RE.search(stem)
    return [t.lower() for t in EVENT_TOKEN_RE.findall(stem[:m.start()] if m else stem)]


def _source_reason(stem: str) -> Optional[str]:
    """None if a non-augmented frame's source is on the allowlist and passes its rule."""
    if any(ev not in REAL_EVENTS for ev in _name_events(stem)):
        return "unlisted_event"
    for prefix, rule in SOURCE_RULES:
        if stem.startswith(prefix):
            if rule == "event":
                return None if stem[len(prefix):].split("_")[0] in REAL_EVENTS else "unlisted_event"
            if rule == "roboflow":
                return None if RF_EXPORT_RE.search(stem) else "not_roboflow_export"
            return None
    return "unlisted_source"


def _exclude_reason(stem: str, by_prefix: Dict[str, List[str]]) -> Optional[str]:
    """Why a frame must not be published, or None. Fails closed: partner markers anywhere, sources
    off the allowlist, and augmented frames whose source can't be traced are all left out. An
    augmented frame is made from exactly one source image (build_det_v5.py), whose stem it keeps
    to 24 characters; every frame sharing that prefix must pass."""
    if PARTNER_RE.search(stem):
        return "partner"
    m = AUG_RE.match(stem)
    if not m:
        return _source_reason(stem)
    sources = by_prefix.get(m.group(1), [])
    if not sources:
        return "aug_untraced"
    for src in sources:
        why = _exclude_reason(src, by_prefix)
        if why:
            return f"aug_of_{why}"
    return None


def _aug_source_index(src: Path, ds: HFDataset) -> Dict[str, List[str]]:
    """Map a 24-character stem prefix to every non-augmented frame that has it, all splits."""
    by_prefix: Dict[str, List[str]] = {}
    for _, img_rel, _ in ds.splits:
        for ip in (src / img_rel).glob("*.jpg"):
            if not AUG_RE.match(ip.stem):
                by_prefix.setdefault(ip.stem[:AUG_SRC_CHARS], []).append(ip.stem)
    return by_prefix


def _generic_reason(stem: str, ds: HFDataset) -> Optional[str]:
    """None if a frame is allowlisted: a Roboflow export, every event in its name is real, or it
    matches the dataset's hand-reviewed pattern. Anything else is left out."""
    if PARTNER_RE.search(stem):
        return "partner"
    events = _name_events(stem)
    if any(ev not in REAL_EVENTS for ev in events):
        return "unlisted_event"
    if RF_EXPORT_RE.search(stem) or events:
        return None
    if ds.reviewed and re.match(ds.reviewed, stem):
        return None
    return "unlisted_source"


def _reasoner(ds: HFDataset, src: Path):
    """stem -> why it must not be published (None = publish), for this dataset."""
    if ds.det_v5_rules:
        by_prefix = _aug_source_index(src, ds)
        return lambda stem: _exclude_reason(stem, by_prefix)
    return lambda stem: _generic_reason(stem, ds)


def _kind_of(name: str, ds: HFDataset) -> str:
    if ds.det_v5_rules:
        return _source_of(name)
    if RF_EXPORT_RE.search(Path(name).stem):
        return "roboflow"
    events = _name_events(Path(name).stem)
    return events[0] if events else "reviewed"


def build_dataset(ds: HFDataset) -> Dict[str, object]:
    """Zip each split (YOLO layout) with only allowlisted frames; return per-source counts."""
    src, out = _ds_paths(ds)
    out.mkdir(parents=True, exist_ok=True)
    why = _reasoner(ds, src)
    stats: Dict[str, object] = {"partner_filter": PARTNER_RE.pattern}
    for split, img_rel, lbl_rel in ds.splits:
        imgs = sorted(p for p in (src / img_rel).iterdir() if p.suffix.lower() in IMG_EXT)
        reasons = {ip: why(ip.stem) for ip in imgs}
        keep = [ip for ip in imgs if reasons[ip] is None]
        excluded = Counter(r for r in reasons.values() if r)
        counts, boxes = Counter(), Counter()
        zpath = out / f"{split}.zip"
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
            for ip in keep:
                lp = src / lbl_rel / f"{ip.stem}.txt"
                zf.write(ip, f"{split}/images/{ip.name}")
                if lp.exists():
                    zf.write(lp, f"{split}/labels/{lp.name}")
                    for line in lp.read_text().splitlines():
                        if line.strip():
                            boxes[ds.names[int(line.split()[0])]] += 1
                counts[_kind_of(ip.name, ds)] += 1
        stats[split] = {"images": len(keep), "excluded": dict(excluded),
                        "by_source": dict(counts.most_common()), "boxes": dict(boxes)}
        print(f"{ds.name} {split}: {len(keep)} images (excluded {dict(excluded)}) -> {zpath}")
    _write_dataset_yaml(ds, out)
    (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    verify_dataset(ds)
    return stats


def _write_dataset_yaml(ds: HFDataset, out: Path) -> None:
    # No "path:" line: Ultralytics then resolves the splits against this file's folder, from any
    # working directory ("path: ." would resolve against the current directory instead).
    lines = ["# Unzip the split zips next to this file, then: yolo train data=dataset.yaml"]
    lines += [f"{split}: {split}/images" for split, _, _ in ds.splits]
    lines += ["names:"] + [f"  {i}: {n}" for i, n in enumerate(ds.names)]
    (out / "dataset.yaml").write_text("\n".join(lines) + "\n")


def verify_dataset(ds: HFDataset) -> None:
    """Gate before any upload: re-read the zips and stop if a single entry is not allowlisted."""
    src, out = _ds_paths(ds)
    why = _reasoner(ds, src)
    bad: List[str] = []
    n = 0
    for split, _, _ in ds.splits:
        with zipfile.ZipFile(out / f"{split}.zip") as zf:
            for name in zf.namelist():
                n += 1
                if not name.startswith(f"{split}/") or why(Path(name).stem):
                    bad.append(name)
    if bad:
        sys.exit(f"REFUSING: {len(bad)} disallowed entries in {out}, e.g. {bad[:3]}. Rebuild with "
                 f"--build-dataset-only {ds.name}.")
    print(f"{ds.name}: verified {n} zip entries, all from allowlisted real sources")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _source_of(name: str) -> str:
    for prefix in ("aug_comb", "aug_occ", "mine_main", "mine_corner", "bumper_equip", "bumper_offpal",
                   "bumper_karthik", "rf_frc", "ch_corner", "hz_", "mv_", "bl_synth"):
        if name.startswith(prefix):
            return prefix.rstrip("_")
    return name.split("_", 1)[0]


def publish_dataset(api, ds: HFDataset, dry_run: bool, private: bool) -> str:
    repo_id = f"{ORG}/{ds.name}"
    src, out = _ds_paths(ds)
    if not (out / "dataset.yaml").exists():
        build_dataset(ds)
    verify_dataset(ds)  # also catches a stale zip built by an older filter
    _write_dataset_yaml(ds, out)
    card = CARDS / f"dataset-{ds.name}.md"
    if not card.exists():
        sys.exit(f"missing dataset card {card}")
    files = _ds_files(ds)
    if dry_run:
        print(f"{repo_id}: README.md + {list(files)}")
        return repo_id
    # Upload private; go public only once the hosted files are exactly the verified ones.
    # A repo that is already public goes private for the upload too, so no unverified state is
    # ever public (it is briefly unavailable during a re-publish).
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    api.update_repo_settings(repo_id, repo_type="dataset", private=True)
    api.upload_file(path_or_fileobj=str(card), path_in_repo="README.md", repo_id=repo_id,
                    repo_type="dataset", commit_message="Dataset card")
    api.upload_folder(folder_path=str(out), repo_id=repo_id, repo_type="dataset", allow_patterns=list(files),
                      commit_message=f"Publish {ds.name} training set from {GITHUB} @ {_git_head()}")
    info = api.dataset_info(repo_id, files_metadata=True)
    remote = {f.rfilename: (f.lfs.sha256 if f.lfs else None) for f in info.siblings}
    expected = {".gitattributes", "README.md", *files}
    if set(remote) != expected:
        api.update_repo_settings(repo_id, repo_type="dataset", private=True)
        sys.exit(f"{repo_id}: hosted files {sorted(remote)} are not exactly {sorted(expected)}; made private")
    for z in (f for f in files if f.endswith(".zip")):
        if remote.get(z) != _sha256(out / z):
            api.update_repo_settings(repo_id, repo_type="dataset", private=True)
            sys.exit(f"{repo_id}: hosted {z} does not match the verified local zip; made private")
    if private:
        print(f"  -> https://huggingface.co/datasets/{repo_id} (verified, PRIVATE)")
        return repo_id
    api.update_repo_settings(repo_id, repo_type="dataset", private=False)
    print(f"  -> https://huggingface.co/datasets/{repo_id}")
    return repo_id


def build_collection(api, include_held: bool) -> None:
    coll = api.create_collection(
        title="Parallax", namespace=ORG, exists_ok=True,
        description=f"FRC Team 2102's vision scouting models and data. Code: {GITHUB}")
    existing = {(item.item_id, item.item_type) for item in coll.items}  # a model and dataset can share an id
    for spec in MODELS:
        repo_id = f"{ORG}/{spec.name}"
        if (spec.hold and not include_held) or (repo_id, "model") in existing:
            continue
        if api.repo_exists(repo_id):
            api.add_collection_item(coll.slug, repo_id, "model", exists_ok=True)
    for d in DATASETS:  # public ones only
        ds = f"{ORG}/{d.name}"
        if (ds, "dataset") not in existing and api.repo_exists(ds, repo_type="dataset") \
                and not api.dataset_info(ds).private:
            api.add_collection_item(coll.slug, ds, "dataset", exists_ok=True)
    print(f"collection: https://huggingface.co/collections/{coll.slug}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--repo", action="append", default=[], help="publish this model repo (repeatable)")
    ap.add_argument("--all", action="store_true", help="publish every model repo not on hold")
    ap.add_argument("--include-held", action="store_true", help="also publish repos on hold")
    ap.add_argument("--dataset", nargs="*", metavar="NAME",
                    help="package and publish these datasets (none named: all of them)")
    ap.add_argument("--build-dataset-only", nargs="*", metavar="NAME", help="package datasets, no upload")
    ap.add_argument("--private", action="store_true", help="upload and verify datasets, but leave them private")
    ap.add_argument("--collection", action="store_true", help="(re)build the Parallax collection")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if a.list:
        for spec in MODELS:
            state = f"HOLD ({spec.hold})" if spec.hold else "ready"
            print(f"{ORG}/{spec.name:34s} {state}")
        for d in DATASETS:
            print(f"{ORG}/{d.name:34s} dataset from {d.src}")
        return
    by_ds = {d.name: d for d in DATASETS}
    if a.build_dataset_only is not None:
        for d in ([by_ds[n] for n in a.build_dataset_only] or DATASETS):
            build_dataset(d)
        return

    from huggingface_hub import HfApi
    api = HfApi(token=_token())
    by_name = {s.name: s for s in MODELS}
    todo = [by_name[n] for n in a.repo] if a.repo else (MODELS if a.all else [])
    for spec in todo:
        if spec.hold and not a.include_held:
            print(f"skip {spec.name}: on hold, {spec.hold} (use --include-held once cleared)")
            continue
        publish_model(api, spec, a.dry_run)
    if a.dataset is not None:
        for d in ([by_ds[n] for n in a.dataset] or DATASETS):
            publish_dataset(api, d, a.dry_run, a.private)
    if a.collection and not a.dry_run:
        build_collection(api, a.include_held)


if __name__ == "__main__":
    main()
