"""The Hugging Face dataset filter publishes only allowlisted real footage and fails closed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hf_publish as hp  # noqa: E402

SOURCES = [
    "hz_2026cur_qm5_f000100",
    "mv_2026cabl_qm34_corner_left_f00599",
    "mv_2026mantatru_qm8_main_f01200",
    "bl_synth_000005_corner_red",
    "bumper_equip_0001_jpg.rf.01acd5cc40b9f05417549e464c8afc01",
    "bumper_equip_neg_equipment_2026alhu_qm51_tablet2_frame00002400",
    "ch_corner_right_000414_0",
]
IDX = {}
for stem in SOURCES:
    IDX.setdefault(stem[:hp.AUG_SRC_CHARS], []).append(stem)


def reason(stem):
    return hp._exclude_reason(stem, IDX)


def test_real_sources_are_kept():
    for stem in ("hz_2026cur_qm5_f000100", "mv_2026cabl_qm34_corner_left_f00599", "ch_corner_right_000414_0",
                 "bumper_equip_0001_jpg.rf.01acd5cc40b9f05417549e464c8afc01",
                 "bumper_equip_neg_equipment_2026alhu_qm51_tablet2_frame00002400",
                 "aug_comb_00096_mv_2026cabl_qm34_corner_"):
        assert reason(stem) is None, stem


def test_partner_frames_and_their_augmentations_are_dropped():
    assert reason("bl_synth_000005_corner_red") == "partner"
    assert reason("mv_2026mantatru_qm8_main_f01200") == "partner"
    assert reason("aug_occ_00002_mv_2026sonartru_qm1_main") == "partner"
    assert reason("aug_comb_00263_mv_2026mantatru_qm8_main") == "partner"


def test_unknown_provenance_fails_closed():
    assert reason("mv_2026newsim_qm1_main_f00001") == "unlisted_event"
    assert reason("drone_2026cur_qm1_f1") == "unlisted_source"
    assert reason("rf_frc_train_1") == "not_roboflow_export"
    assert reason("aug_comb_00001_zz_unknown_source_frame_") == "aug_untraced"


def test_no_listed_event_is_a_sim():
    assert not any(hp.PARTNER_RE.search(ev) for ev in hp.REAL_EVENTS)


def _ds(name):
    return next(d for d in hp.DATASETS if d.name == name)


def test_bumper_and_field_sets_allowlist():
    bump, fld = _ds("parallax-bumper-detector"), _ds("parallax-field-detector")
    ok = [
        (bump, ("0120_jpg.rf.8ffd5ac2ba499d638153de321b6f1c09", "neg_equipment_2026alhu_qm51_tablet2_frame00002400",
               "neg2026cur_qm11_bin_hub_robot_47_12_frame000350", "neg_2026mosl_qm46_hub_frame00001536",
               "neg_seed_user_negs_seed_3")),
        (fld, ("2026alhu_qm51_f000899", "2026hop_match_f01200", "qm8_f011898", "qm11_dense_f000320",
              "bg_qm11_bin_overflow_fixed_frame001070")),
    ]
    for ds, stems in ok:
        for stem in stems:
            assert hp._generic_reason(stem, ds) is None, (ds.name, stem)
    assert hp._generic_reason("neg_2026mantatru_qm8_hub_frame1", bump) == "partner"
    assert hp._generic_reason("neg_2026newsim_qm1_hub_frame1", bump) == "unlisted_event"
    assert hp._generic_reason("qm9_f000001", fld) == "unlisted_source"
    assert hp._generic_reason("seed_user_negs_seed_3", fld) == "unlisted_source"


def test_event_keys_are_checked_everywhere_in_a_name():
    bump = _ds("parallax-bumper-detector")
    # a Roboflow-style name is no pass for an unlisted event before .rf.<hash>
    assert hp._generic_reason("2026newsim_qm1_f1_jpg.rf.01acd5cc40b9f05417549e464c8afc01", bump) == "unlisted_event"
    # an event key with no delimiter in front still counts, next to a real one
    assert hp._generic_reason("neg_2026cur_qm1_x2026newsim_f1", bump) == "unlisted_event"
    assert reason("hz_2026cur_qm1_x2026newsim_f000100") == "unlisted_event"
    # hex in a Roboflow hash is not an event
    assert hp._generic_reason("0001_jpg.rf.2021cbbd5cc40b9f05417549e464c8af", bump) is None


def test_event_keys_any_case_and_glued_digits():
    bump = _ds("parallax-bumper-detector")
    for stem in ("neg_2026cur_qm1_2026NEWSIM_f1", "neg_2026cur2_qm1_f1", "neg_2026cur_qm1_x12026newsim",
                 "neg_2026cur2026newsim_qm1_f1", "2026NEWSIM_qm1_f1_jpg.rf.01acd5cc40b9f05417549e464c8afc01"):
        assert hp._generic_reason(stem, bump) == "unlisted_event", stem
    assert hp._generic_reason("neg_2026CUR_qm5_hub_frame1", bump) is None  # a real key, in capitals
    assert reason("hz_2026CUR_qm5_f000100") == "unlisted_event"  # det_v5 rules: exact keys only
    assert reason("hz_2026cur9_qm5_f000100") == "unlisted_event"
