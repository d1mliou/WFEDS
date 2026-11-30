"""Tests for the pure helpers of scripts/validation/initial_state_accessibility.py."""

import initial_state_accessibility as isa


def _rec(sid, period, status, pop=10):
    return dict(settlement_id=sid, period=period, status=status, population=pop)


def test_settlement_timeline_first_hours():
    recs = [_rec("S1", 2, "cut_off"), _rec("S1", 0, "ok"), _rec("S1", 3, "impacted"),
            _rec("S2", 1, "ok"), _rec("S2", 2, "ok")]
    tl = isa.settlement_timeline(recs)
    assert tl["S1"] == dict(first_at_risk=0, first_cut_off=2, first_impacted=3, population=10)
    assert tl["S2"]["first_cut_off"] is None and tl["S2"]["first_impacted"] is None


def test_hourly_counts_and_unknown_population():
    recs = [_rec("S1", 0, "ok"), _rec("S2", 0, "cut_off", None), _rec("S1", 1, "impacted")]
    c = isa.hourly_counts(recs, [0, 1, 2])
    assert c[0] == dict(hour=0, at_risk=2, routed=1, cut_off=1, impacted=0,
                        population_known=10, population_unknown=1)
    assert c[1]["impacted"] == 1 and c[2]["at_risk"] == 0


def test_compare_settlements_groups_and_sign_of_differences():
    ref = isa.settlement_timeline([_rec("S1", 0, "ok"), _rec("S1", 4, "cut_off"),
                                   _rec("S2", 1, "ok")])
    a = isa.settlement_timeline([_rec("S1", 3, "ok"), _rec("S1", 5, "cut_off"),
                                 _rec("S3", 6, "ok")])
    rows = {r["settlement_id"]: r for r in isa.compare_settlements(ref, a)}
    assert rows["S1"]["group"] == "both"
    assert rows["S1"]["diff_at_risk_h"] == 3        # later in run A -> positive
    assert rows["S1"]["diff_cut_off_h"] == 1
    assert rows["S2"]["group"] == "reference_only" and rows["S2"]["diff_at_risk_h"] is None
    assert rows["S3"]["group"] == "other_only"
