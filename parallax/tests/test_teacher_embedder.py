"""Fast CPU-only tests for the S4 same-robot embedder (scripts/teacher/students/embedder.py)."""
import json
from collections import Counter

import numpy as np
import pytest

from scripts.teacher.students import embedder as S4


def _rec(event, mk, team, det="robot", trk="r0", alliance="red", t=0.0, i=0):
    roster = {"red": ["1", "2", "3"], "blue": ["4", "5", "6"]}
    return {"path": f"{event}/{mk}/crops/{trk}_{i}.jpg", "event": event, "match_key": mk,
            "detector": det, "team": team, "t_sec": t, "tracklet_id": trk, "roster": roster,
            "alliance": S4.team_alliance(roster, team) or alliance}


def _toy_records():
    recs = []
    i = 0
    for m in ("2026xx_qm1", "2026xx_qm2", "2026xx_qm3"):
        for team in ("1", "2", "3", "4", "5", "6"):
            for det in ("robot", "bumper"):
                for c in range(3):
                    recs.append(_rec("2026xx", m, team, det, trk=f"{det[0]}{team}", i=i))
                    i += 1
    return recs


def test_record_split_holds_out_test_gt_and_val_events():
    assert S4.record_split("2026alhu_qm1") == "test"
    assert S4.record_split("2025casd_qm6") == "test"
    assert S4.record_split("2026cur_qm8") == "excluded"
    assert S4.record_split(f"{S4.VAL_EVENTS[0]}_qm1") == "val"
    assert S4.record_split("2026hop_qm1") == "train"


def test_identity_key_is_event_and_team():
    a = _rec("2025cur", "2025cur_qm1", "254")
    b = _rec("2026cur", "2026cur_qm22", "254")
    assert S4.ident(a) != S4.ident(b)


def test_load_match_records_propagates_and_drops_off_alliance(tmp_path):
    md = tmp_path / "2026xx" / "2026xx_qm1"
    md.mkdir(parents=True)
    roster = {"red": ["1", "2", "3"], "blue": ["4", "5", "6"]}
    rows = [
        {"event": "2026xx", "match_key": "2026xx_qm1", "detector": "bumper", "tracklet_id": "b0",
         "t_sec": 1.0, "path": "2026xx/2026xx_qm1/crops/b0_1.jpg", "roster": roster},
        {"event": "2026xx", "match_key": "2026xx_qm1", "detector": "bumper", "tracklet_id": "b0",
         "t_sec": 2.0, "path": "2026xx/2026xx_qm1/crops/b0_2.jpg", "roster": roster},
        {"event": "2026xx", "match_key": "2026xx_qm1", "detector": "bumper", "tracklet_id": "b1",
         "t_sec": 2.0, "path": "2026xx/2026xx_qm1/crops/b1_2.jpg", "roster": roster},
        {"event": "2026xx", "match_key": "2026xx_qm1", "detector": "robot", "tracklet_id": "r0",
         "t_sec": 1.0, "path": "2026xx/2026xx_qm1/crops/r0_1.jpg", "roster": roster},
        {"event": "2026xx", "match_key": "2026xx_qm1", "detector": "robot", "tracklet_id": "r0",
         "t_sec": 3.0, "path": "2026xx/2026xx_qm1/crops/r0_3.jpg", "roster": roster},
    ]
    (md / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (md / "labels_jev.jsonl").write_text("\n".join(json.dumps(d) for d in [
        {"tracklet_id": "b0", "decision": "team", "team": "2", "off_alliance": False},
        {"tracklet_id": "b1", "decision": "team", "team": "5", "off_alliance": True},
    ]))
    (md / "labels_robot.jsonl").write_text("\n".join(json.dumps(d) for d in [
        {"path": rows[3]["path"], "team": "2", "off_alliance": False},
        {"path": rows[4]["path"], "team": None, "off_alliance": False},
    ]))
    recs = S4.load_match_records(md)
    assert [(r["detector"], r["team"]) for r in recs] == [("bumper", "2"), ("bumper", "2"), ("robot", "2")]
    assert all(r["alliance"] == "red" for r in recs)


def test_sampler_batches_are_p_by_k_with_cooccurring_identities():
    recs = _toy_records()
    robots = [r for r in recs if r["detector"] == "robot"]
    s = S4.IdentityBatchSampler(robots, p=6, k=4, steps=5, seed=1)
    for b in s:
        ids = Counter(S4.ident(robots[i]) for i in b)
        assert len(ids) == 6 and set(ids.values()) == {4}
        # K crops of an identity spread over its matches (3 matches available)
        for idk in ids:
            ms = {robots[i]["match_key"] for i in b if S4.ident(robots[i]) == idk}
            assert len(ms) == 3


def test_sampler_bumper_fraction():
    recs = _toy_records()
    s = S4.IdentityBatchSampler(recs, p=6, k=4, steps=200, bumper_frac=0.25, seed=0)
    dets = Counter(recs[i]["detector"] for b in s for i in b)
    frac = dets["bumper"] / sum(dets.values())
    assert 0.18 < frac < 0.32
    s0 = S4.IdentityBatchSampler(recs, p=6, k=4, steps=20, bumper_frac=0.0, seed=0)
    assert all(recs[i]["detector"] == "robot" for b in s0 for i in b)


def test_supcon_loss_prefers_clustered_embeddings():
    torch = pytest.importorskip("torch")
    labels = torch.tensor([0, 0, 1, 1, 2, 2])
    good = torch.nn.functional.normalize(torch.eye(3)[labels] + 0.01 * torch.randn(6, 3), dim=1)
    bad = torch.nn.functional.normalize(torch.randn(6, 3), dim=1)
    assert float(S4.supcon_loss(good, labels)) < float(S4.supcon_loss(bad, labels))
    # no positives at all -> zero loss, finite gradient
    z = torch.nn.functional.normalize(torch.randn(3, 4), dim=1).requires_grad_()
    S4.supcon_loss(z, torch.tensor([0, 1, 2])).backward()
    assert torch.isfinite(z.grad).all()


def test_auc_fast():
    y = np.array([1, 1, 0, 0])
    assert S4.auc_fast(np.array([0.9, 0.8, 0.1, 0.2]), y) == 1.0
    assert S4.auc_fast(np.array([0.1, 0.2, 0.9, 0.8]), y) == 0.0
    assert S4.auc_fast(np.array([0.5, 0.5, 0.5, 0.5]), y) == 0.5
    assert np.isnan(S4.auc_fast(np.array([0.1, 0.2]), np.array([1, 1])))


def test_metrics_perfect_and_random_embeddings():
    recs = [r for r in _toy_records() if r["detector"] == "robot"]
    team_vec = {t: np.eye(8)[int(t)] for t in "123456"}
    E = np.stack([team_vec[r["team"]] for r in recs]).astype(np.float32)
    m = S4.evaluate(E, recs, per_event=False)["all"]
    assert m["within_match_auc"] == 1.0 and m["cross_match_auc"] == 1.0
    assert m["lineup_crop6_top1"] == 1.0 and m["lineup_trk3_top1"] == 1.0
    assert m["lineup_mean_candidates6"] == 6
    rng = np.random.default_rng(0)
    m2 = S4.evaluate(rng.normal(size=(len(recs), 16)), recs, per_event=False)["all"]
    assert 0.3 < m2["cross_match_auc"] < 0.7


def test_lineup_gallery_excludes_own_match():
    # team "1" appears only in qm1: no gallery from other matches -> not scored
    recs = [_rec("2026xx", "2026xx_qm1", "1", i=0), _rec("2026xx", "2026xx_qm1", "2", i=1),
            _rec("2026xx", "2026xx_qm2", "2", i=2)]
    E = np.eye(3, dtype=np.float32)
    m = S4.lineup_top1(E, recs)
    assert m["lineup_crop6_n"] == 2  # only the two team-"2" crops have a gallery


def test_augment_keeps_valid_image():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (90, 120, 3), dtype=np.uint8)
    for _ in range(20):
        out = S4.augment(img, rng)
        assert out.dtype == np.uint8 and out.ndim == 3 and min(out.shape[:2]) >= 4


def test_net_forward_cpu_random_init():
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    net = S4.build_net(pretrained=False, train_blocks=2, dim=16)
    trainable = {n.split(".")[1] for n, p in net.backbone.named_parameters()
                 if p.requires_grad and n.startswith("blocks.")}
    assert trainable == {"10", "11"}
    z = net(torch.randn(2, 3, 64, 64))
    assert z.shape == (2, 16)
    assert torch.allclose(z.norm(dim=1), torch.ones(2), atol=1e-4)


def test_record_split_include_train_val_recovers_train_event_val_matches():
    from scripts.teacher.events import val_matches
    vm = val_matches("2026hop")[0]
    assert S4.record_split(vm, include_train_val=True) == "train"
    assert S4.record_split(vm, include_train_val=False) == "excluded"
    # Held-out test, val events, and GT remain untouched either way
    assert S4.record_split("2026alhu_qm1", include_train_val=True) == "test"
    assert S4.record_split("2026cur_qm8", include_train_val=True) == "excluded"
    assert S4.record_split(f"{S4.VAL_EVENTS[0]}_qm1", include_train_val=True) == "val"


def test_sampler_no_duplicates_event_grouped_and_cross_alliance():
    # Two events, 2 matches each, team "1" flips red -> blue across matches
    recs = []
    i = 0
    for ev in ("2026aa", "2025bb"):
        for mi, flip in enumerate((False, True)):
            roster = {"red": ["4", "5", "6"], "blue": ["1", "2", "3"]} if flip else {"red": ["1", "2", "3"], "blue": ["4", "5", "6"]}
            mk = f"{ev}_qm{mi + 1}"
            for team in ("1", "2", "3", "4", "5", "6"):
                for c in range(3):
                    recs.append({
                        "path": f"{ev}/{mk}/crops/r{team}_{i}.jpg", "event": ev, "match_key": mk,
                        "detector": "robot", "team": team, "t_sec": float(c), "tracklet_id": f"r{team}",
                        "roster": roster, "alliance": S4.team_alliance(roster, team),
                    })
                    i += 1
    s = S4.IdentityBatchSampler(recs, p=6, k=4, steps=10, seed=0, event_grouped=True)
    for b in s:
        # No duplicate crop indices when each identity has 6 crops >= k=4
        assert len(b) == len(set(b)) == 24
        # Event-grouped: all 6 identities come from ONE event
        evs = {recs[idx]["event"] for idx in b}
        assert len(evs) == 1
        # Cross-alliance preference: each identity gets crops from BOTH red and blue matches
        by_id = {}
        for idx in b:
            by_id.setdefault(S4.ident(recs[idx]), set()).add(recs[idx]["alliance"])
        assert all(als == {"red", "blue"} for als in by_id.values())


def test_mask_bottom_and_v2_augment():
    img = np.full((100, 120, 3), 200, dtype=np.uint8)
    masked = S4.mask_bottom(img, frac=0.45, fill=(10, 20, 30))
    assert (masked[:55] == 200).all()
    assert (masked[55:] == np.array([10, 20, 30], dtype=np.uint8)).all()
    rng = np.random.default_rng(42)
    for _ in range(15):
        out = S4.augment(img, rng, bumper_erase_p=0.8, erase_p=0.8,
                         bumper_swap_rb_p=0.8, hflip_p=0.5, rot_deg=8.0)
        assert out.dtype == np.uint8 and out.ndim == 3 and min(out.shape[:2]) >= 4


def test_koleo_ms_and_subcenter_arcface_losses():
    torch = pytest.importorskip("torch")
    labels = torch.tensor([0, 0, 1, 1, 2, 2])
    good = torch.nn.functional.normalize(torch.eye(4)[labels] + 0.02 * torch.randn(6, 4), dim=1)
    collapsed = torch.nn.functional.normalize(torch.ones(6, 4) + 0.01 * torch.randn(6, 4), dim=1)
    assert float(S4.koleo_loss(good, labels)) < float(S4.koleo_loss(collapsed, labels))
    assert float(S4.ms_loss(good, labels)) < float(S4.ms_loss(collapsed, labels))
    arc = S4.build_subcenter_arcface(num_classes=3, dim=4, k_sub=2)
    z = good.clone().detach().requires_grad_()
    loss = S4.koleo_loss(z, labels) + S4.ms_loss(z, labels) + arc(z, labels)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(z.grad).all()


def test_llrd_param_groups_ema_and_lora_merge_roundtrip(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    net = S4.build_net(pretrained=False, train_blocks=4, dim=16, pool="cls_parts",
                       head="bnneck", head_dropout=0.1, drop_path_rate=0.1)
    groups = S4.build_param_groups(net, lr_backbone=1e-4, lr_head=1e-3, weight_decay=0.05, llrd=0.5)
    # Verify no-decay groups exist and LLRD produces strictly lower LR for earlier blocks
    wds = {g["weight_decay"] for g in groups}
    assert 0.0 in wds and 0.05 in wds
    bb_lrs = sorted({round(g["base_lr"], 10) for g in groups if g["is_backbone"]})
    assert len(bb_lrs) == 4 and bb_lrs[-1] == pytest.approx(1e-4) and bb_lrs[0] == pytest.approx(1e-4 * 0.5**3)

    ema = S4.ModelEMA(net, decay=0.9)
    ema.update(net)
    assert ema.updates == 1

    # LoRA inject -> non-zero B -> verify merge matches unmerged forward and reloads via load_net
    net_lora = S4.build_net(pretrained=False, train_blocks=2, dim=16, pool="cls_attn", head="bnneck")
    n_wrapped = S4.inject_lora(net_lora, rank=4, train_blocks=2)
    assert n_wrapped == 8  # 2 blocks x 4 projections
    with torch.no_grad():
        for n, p in net_lora.named_parameters():
            if n.endswith("lora_b"):
                p.normal_(0, 0.05)
    net_lora.eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        y_before = net_lora(x)
    cfg = S4.TrainCfg(name="test_lora", train_blocks=2, dim=16, pool="cls_attn", head="bnneck",
                      size=64, lora_rank=4)
    ck_path = tmp_path / "lora_merged.pt"
    S4._save_ckpt(net_lora, cfg, ck_path, {"step": 1})
    reloaded, ck = S4.load_net(ck_path, device="cpu")
    assert ck["input"]["size"] == 64 and ck["cfg"]["pool"] == "cls_attn"
    with torch.no_grad():
        y_after = reloaded(x)
    assert torch.allclose(y_before, y_after, atol=1e-2)  # fp16 checkpoint rounding


def test_v2_pools_heads_and_diagnostics():
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    x = torch.randn(2, 3, 64, 64)
    for pool in ("cls", "cls_attn", "cls_parts"):
        for head in ("mlp", "bnneck", "linear"):
            net = S4.build_net(pretrained=False, train_blocks=1, dim=16, pool=pool, head=head)
            net.eval()
            with torch.no_grad():
                z = net(x)
            assert z.shape == (2, 16)
            assert torch.allclose(z.norm(dim=1), torch.ones(2), atol=1e-4)

    # Diagnostics: color_flip_aucs + effective_rank + _selection_score
    recs = []
    i = 0
    for mi, flip in enumerate((False, True)):
        roster = {"red": ["4", "5", "6"], "blue": ["1", "2", "3"]} if flip else {"red": ["1", "2", "3"], "blue": ["4", "5", "6"]}
        for t in ("1", "2", "3", "4", "5", "6"):
            for _ in range(2):
                recs.append({
                    "path": f"p{i}", "event": "2026xx", "match_key": f"2026xx_qm{mi + 1}",
                    "detector": "robot", "team": t, "t_sec": 0.0, "tracklet_id": f"r{t}",
                    "roster": roster, "alliance": S4.team_alliance(roster, t),
                })
                i += 1
    E = np.stack([np.eye(8)[int(r["team"])] for r in recs]).astype(np.float32)
    cf = S4.color_flip_aucs(E, recs)
    assert cf["xmatch_color_flip_hard_auc"] == 1.0
    er = S4.effective_rank(E)
    # 6 equal-weight orthogonal one-hot classes centered around their mean span a 5-simplex
    assert er["eff_rank"] == pytest.approx(5.0, abs=1e-3)
    sel = S4._selection_score({"cross_match_auc": 0.9, "nobump_cross_auc": 0.8, "xmatch_color_flip_hard_auc": 0.85}, "balanced")
    assert sel == pytest.approx(0.5 * 0.9 + 0.3 * 0.8 + 0.2 * 0.85)
