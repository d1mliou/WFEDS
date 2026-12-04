"""Tests for the pure helpers of scripts/validation/static_vs_dynamic.py.

The data-backed reconstruction is checked against the stored run itself (its
own agreement report); these tests pin the small rules it is built on."""

import networkx as nx
import pytest

import static_vs_dynamic as svd


def _graph():
    g = nx.MultiDiGraph()
    # a -> b has two parallel edges: key 0 is shorter, key 1 has lower friction cost
    g.add_edge("a", "b", key=0, length=100.0, evac_w=500.0)
    g.add_edge("a", "b", key=1, length=120.0, evac_w=130.0)
    g.add_edge("b", "c", key=0, length=50.0, evac_w=50.0)
    return g


def test_settlement_id_rounds_coordinates_to_decimetre():
    assert svd.settlement_id("Voutas", 438078.04, 4302643.96) == "Voutas@438078.0,4302644.0"


def test_assert_unique_ids_accepts_distinct_and_rejects_duplicates():
    svd.assert_unique_ids(["a@1.0,2.0", "a@1.0,3.0"])
    with pytest.raises(ValueError, match="not unique"):
        svd.assert_unique_ids(["a@1.0,2.0", "b@0.0,0.0", "a@1.0,2.0"])


def test_path_edges_picks_lowest_weight_parallel_edge():
    g = _graph()
    assert svd.path_edges(g, ["a", "b", "c"], "evac_w") == [("a", "b", 1), ("b", "c", 0)]
    assert svd.path_edges(g, ["a", "b", "c"], "length") == [("a", "b", 0), ("b", "c", 0)]


def test_parallel_key_conflicts_reports_only_disagreeing_hops():
    g = _graph()
    assert svd.parallel_key_conflicts(g, ["a", "b", "c"], "evac_w", "length") == [("a", "b", 1, 0)]
    g["a"]["b"][1]["length"] = 90.0          # now both rules pick key 1
    assert svd.parallel_key_conflicts(g, ["a", "b", "c"], "evac_w", "length") == []


def _hour(t, status, routes=None, removed=(), candidates=("D", "E"), eligible=("D", "E")):
    return dict(period=t, status=status, routes=routes or {}, removed=[list(e) for e in removed],
                candidate_ids=list(candidates), eligible_ids=list(eligible))


def _route(dest, edges, km=2.0):
    return dict(dest_id=dest, dest_name=dest, length_km=km, edges=[list(e) for e in edges])


def _toy_hours():
    e1, e2 = (1, 2, 0), (2, 3, 0)
    return [
        # hour 0: S1 routed (subgroup A), S2 at risk but cut off, S3 not yet at risk
        _hour(0, {"S1": "ok", "S2": "cut_off"}, {"S1": _route("D", [e1, e2])}),
        # hour 1: S2 routed for the first time (subgroup B); nothing removed yet
        _hour(1, {"S1": "ok", "S2": "ok", "S3": "cut_off"},
              {"S1": _route("D", [e1, e2]), "S2": _route("E", [e2])}),
        # hour 2: edge e1 removed; D left the candidate pool; E within clearance
        _hour(2, {"S1": "ok", "S2": "cut_off", "S3": "impacted"},
              {"S1": _route("F", [(5, 6, 0)], km=3.5)}, removed=[e1],
              candidates=("E", "F"), eligible=("F",)),
    ]


def test_static_plans_groups_and_never_routed():
    plans, never = svd.static_plans(_toy_hours())
    assert {s: p["subgroup"] for s, p in plans.items()} == {"S1": "A", "S2": "B"}
    assert plans["S2"]["baseline_hour"] == 1 and plans["S2"]["dest_id"] == "E"
    assert never == ["S3"]


def test_static_status_failure_causes_and_comparable_set():
    hours = _toy_hours()
    plans, _ = svd.static_plans(hours)
    rows = {(r["settlement_id"], r["hour"]): r for r in svd.static_status(hours, plans)}

    assert ("S2", 0) not in rows                       # no plan before its baseline hour
    assert not rows[("S1", 1)]["static_failed"]
    s1 = rows[("S1", 2)]                               # edge cut and destination left the pool
    assert s1["fail_edge"] and s1["n_cut_edges"] == 1
    assert s1["fail_destination"] and s1["dest_not_candidate"] and not s1["dest_within_clearance"]
    assert s1["dynamic_dest_id"] == "F" and s1["comparable"]
    s2 = rows[("S2", 2)]                               # destination still a candidate but not eligible
    assert not s2["fail_edge"] and s2["dest_within_clearance"] and not s2["dest_not_candidate"]
    assert s2["dynamic_status"] == "cut_off" and s2["comparable"]


def test_static_status_marks_impacted_and_not_at_risk_as_not_comparable():
    hours = _toy_hours()
    hours[2]["status"]["S1"] = "impacted"
    del hours[2]["status"]["S2"]
    plans, _ = svd.static_plans(hours)
    rows = {(r["settlement_id"], r["hour"]): r for r in svd.static_status(hours, plans)}
    assert not rows[("S1", 2)]["comparable"]
    assert rows[("S2", 2)]["dynamic_status"] == "not_at_risk" and not rows[("S2", 2)]["comparable"]


def _checks(hours):
    plans, _ = svd.static_plans(hours)
    return svd.consistency_checks(hours, plans, svd.static_status(hours, plans))


def test_consistency_checks_pass_on_a_consistent_toy_run():
    res = _checks(_toy_hours())
    assert res["all_ok"]
    assert res["transitions"]["transitions"] == [("S2", 2)]
    assert res["loss_of_access"]["checked"] > 0


def test_loss_of_access_violation_is_caught():
    hours = _toy_hours()
    hours[2]["eligible_ids"] = ["E", "F"]           # S2's destination stays eligible...
    hours[2]["candidate_ids"] = ["E", "F"]           # ...yet the dynamic run says cut_off
    res = _checks(hours)
    assert not res["loss_of_access"]["ok"] and ("S2", 2) in res["loss_of_access"]["violations"]
    assert not res["transitions"]["ok"] and not res["all_ok"]


def test_recovery_of_a_static_route_is_recorded():
    hours = _toy_hours()
    hours.append(_hour(3, {"S1": "ok", "S2": "cut_off"}, {"S1": _route("F", [(5, 6, 0)])},
                       removed=[], candidates=("D", "E", "F"), eligible=("D", "E", "F")))
    res = _checks(hours)
    assert not res["cumulative"]["ok"]
    assert {"settlement_id": "S1", "hour": 3, "was_edge": True, "was_destination": True} \
        in res["cumulative"]["recoveries"]


def _indicators(hours, pop=None):
    plans, _ = svd.static_plans(hours)
    return svd.indicators(svd.static_status(hours, plans), plans, pop, block=1)


def test_indicators_failure_counts_and_denominators():
    ind = _indicators(_toy_hours())
    h2 = next(r for r in ind["by_hour"] if r["hour"] == 2)
    assert (h2["all_n"], h2["all_static_failed"], h2["all_dynamic_cut_off"]) == (2, 2, 1)
    assert (h2["A_n"], h2["B_n"]) == (1, 1)
    assert h2["all_static_share"] == 1.0 and h2["all_dynamic_share"] == 0.5


def test_preserved_access_kind_signed_delta_and_unknown_population():
    ind = _indicators(_toy_hours(), pop={"S1": None, "S2": 40})
    (p,) = ind["preserved"]
    assert p["settlement_id"] == "S1" and p["hour"] == 2
    assert p["kind"] == "changed_destination" and p["delta_length_km"] == 1.5
    h2 = next(r for r in ind["by_hour_preserved"] if r["hour"] == 2)
    assert (h2["population_known"], h2["population_unknown"]) == (0, 1)


def test_temporal_indicator_and_censoring():
    t = {x["settlement_id"]: x for x in _indicators(_toy_hours())["temporal"]}
    assert t["S1"]["first_static_failure"] == 2 and t["S1"]["dynamic_right_censored"]
    assert t["S1"]["extra_hours"] is None and t["S1"]["censored_at"] == 2
    assert t["S2"]["first_static_failure"] == 2 and t["S2"]["first_dynamic_cut_off"] == 2
    assert t["S2"]["extra_hours"] == 0


def test_failure_causes_on_the_toy_run():
    ind = _indicators(_toy_hours())
    c = {x["settlement_id"]: x for x in ind["causes"]}
    # S1: edge cut and destination left the pool in the same hour
    assert c["S1"]["cause_by_end"] == "both" and c["S1"]["first_cause"] == "both_same_hour"
    assert c["S1"]["first_failure_hour"] == 2 and c["S1"]["first_destination_reason"] == "not_candidate"
    # S2: destination within the clearance only
    assert c["S2"]["cause_by_end"] == "destination_only" and c["S2"]["first_cause"] == "destination"
    assert c["S2"]["first_road_hour"] is None and c["S2"]["first_destination_reason"] == "within_clearance"
    summary = {s["group"]: s for s in ind["causes_summary"]}
    assert summary["all"]["plans"] == 2 and summary["all"]["by_end_both"] == 1
    assert summary["A"]["first_both_same_hour"] == 1 and summary["B"]["first_destination"] == 1


def _cause_row(sid, hour, edge=False, dest=False, not_cand=False, comparable=True):
    return dict(settlement_id=sid, hour=hour, static_failed=edge or dest, fail_edge=edge,
                fail_destination=dest, dest_not_candidate=dest and not_cand, comparable=comparable)


def test_failure_causes_keep_first_cause_apart_from_causes_by_end():
    plans = {"R": dict(subgroup="A", baseline_hour=0), "D": dict(subgroup="B", baseline_hour=1),
             "N": dict(subgroup="B", baseline_hour=2)}
    rows = [
        # R: road at hour 1, destination joins at hour 3
        _cause_row("R", 0), _cause_row("R", 1, edge=True), _cause_row("R", 2, edge=True),
        _cause_row("R", 3, edge=True, dest=True, not_cand=True),
        # D: destination first (within clearance), then not a candidate, then road
        _cause_row("D", 1), _cause_row("D", 2, dest=True), _cause_row("D", 3, edge=True, dest=True, not_cand=True),
        # N: never fails; not comparable at the last hour
        _cause_row("N", 2), _cause_row("N", 3, comparable=False),
    ]
    res = svd.failure_causes(rows, plans)
    c = {x["settlement_id"]: x for x in res["by_plan"]}
    assert (c["R"]["cause_by_end"], c["R"]["first_cause"], c["R"]["first_failure_hour"]) == ("both", "road", 1)
    assert (c["R"]["first_road_hour"], c["R"]["first_destination_hour"]) == (1, 3)
    assert (c["D"]["cause_by_end"], c["D"]["first_cause"]) == ("both", "destination")
    assert c["D"]["first_destination_reason"] == "within_clearance"
    assert c["N"]["cause_by_end"] == "none" and c["N"]["first_cause"] == "none"
    assert c["N"]["first_failure_hour"] is None and c["N"]["comparable_at_end"] is False
    s = {x["group"]: x for x in res["summary"]}["all"]
    assert (s["by_end_both"], s["by_end_none"], s["first_road"], s["first_destination"]) == (2, 1, 1, 1)
    assert sum(s[f"by_end_{k}"] for k in svd.CAUSE_GROUPS) == s["plans"] == 3
    assert sum(s[f"first_{k}"] for k in svd.FIRST_CAUSES) == 3


def test_subgroup_indicators_split_kept_access_extra_hours_and_population():
    ind = _indicators(_toy_hours(), pop={"S1": None, "S2": 40})
    s = {x["group"]: x for x in ind["subgroup_summary"]}
    # A is S1: access kept at hour 2 by a changed destination, dynamic side censored
    assert (s["A"]["plans"], s["A"]["kept_settlement_hours"], s["A"]["kept_settlements"]) == (1, 1, 1)
    assert (s["A"]["kept_first_hour"], s["A"]["kept_last_hour"], s["A"]["kept_changed_destination"]) == (2, 2, 1)
    assert (s["A"]["population_known"], s["A"]["population_unknown"]) == (0, 1)
    assert (s["A"]["kept_population_known"], s["A"]["kept_population_unknown"]) == (0, 1)
    assert s["A"]["both_failure_hours_observed"] == 0 and s["A"]["dynamic_right_censored"] == 1
    # B is S2: no access kept, both failures in the same hour
    assert s["B"]["kept_settlement_hours"] == 0 and s["B"]["kept_first_hour"] is None
    assert s["B"]["extra_hours"] == "0" and s["B"]["gaining_hours"] == 0
    assert (s["all"]["plans"], s["all"]["population_known"], s["all"]["population_unknown"]) == (2, 40, 1)
    h2 = next(r for r in ind["preserved_by_hour_subgroup"] if r["hour"] == 2)
    assert (h2["A_kept"], h2["B_kept"], h2["all_kept"]) == (1, 0, 1)


def test_never_routed_table_shows_impacted_inside_the_group():
    hours = _toy_hours()
    _, never = svd.static_plans(hours)
    (r,) = svd.never_routed_table(hours, never, {"S3": 12})
    assert (r["settlement_id"], r["population"], r["first_at_risk_hour"]) == ("S3", 12, 1)
    assert r["states"] == "cut_off impacted" and r["first_impacted_hour"] == 2
    (r,) = svd.never_routed_table(hours, never, {})
    assert r["population"] is None                     # missing, never zero


def test_state_differences_full_and_clearance_independent():
    stored = {"S1": ("ok", "A", 2.0), "S2": ("cut_off", None, None), "S3": ("impacted", None, None)}
    other = {"S1": ("ok", "B", 5.0), "S2": ("ok", "A", 3.0), "S3": ("impacted", None, None)}
    # at the run's own clearance every routing difference counts
    assert [d[0] for d in svd.state_differences(stored, other, full=True)] == ["S1", "S2"]
    # at another clearance routed/cut_off and destinations may change
    assert svd.state_differences(stored, other, full=False) == []
    # but the at-risk set and the impacted ones may not
    other_bad = dict(other, S3=("cut_off", None, None), S4=("ok", "A", 1.0))
    assert [d[0] for d in svd.state_differences(stored, other_bad, full=False)] == ["S3", "S4"]


def test_plan_changes_counts_each_kind_apart():
    def plan(h, dest, edges):
        return dict(baseline_hour=h, dest_id=dest, edges=edges)
    ref = {"S1": plan(0, "D", [(1, 2, 0)]), "S2": plan(1, "D", [(1, 2, 0)]),
           "S3": plan(2, "E", [(3, 4, 0)]), "S4": plan(3, "E", [])}
    other = {"S1": plan(0, "D", [(1, 2, 0)]), "S2": plan(2, "F", [(5, 6, 0)]),
             "S3": plan(2, "E", [(3, 5, 0)]), "S5": plan(4, "D", [])}
    ch = svd.plan_changes(ref, other)
    assert ch["baseline_hour_changed"] == ["S2"] and ch["destination_changed"] == ["S2"]
    assert ch["same_destination_other_route"] == ["S3"]
    assert ch["only_in_reference"] == ["S4"] and ch["only_in_other"] == ["S5"]
    assert ch["n_destination_changed"] == 1


def test_removed_edges_is_the_set_difference_by_identity():
    g = _graph()
    cut = g.copy()
    cut.remove_edge("a", "b", key=0)
    assert svd.removed_edges(g, cut) == {("a", "b", 0)}
    assert svd.removed_edges(g, g.copy()) == set()
