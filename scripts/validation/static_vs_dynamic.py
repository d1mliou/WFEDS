"""Static versus dynamic routing on a stored WFEDS run (article analysis).

Question: how much does the hourly rerouting of WFEDS add over a route plan that
is fixed at each settlement's first routed hour and never updated? The protocol
is the supervisor's of 2026-11-23; the method and the agreed implementation
decisions are in the vault note "Methods/Static vs dynamic routing comparison".

No new fire simulation. Every hour of the stored run is re-solved from its
stored perimeter with the UNMODIFIED WFEDS functions, and the result must agree
with what the run stored before anything else is computed.

Steps (each refuses to run if the previous one did not pass):
  1 reconstruct  re-solve every hour and agree with the stored run
  2 static       static plans (subgroups A, B, never routed) and failures
  3 checks       the protocol's consistency checks
  4 indicators   failure counts, access kept by rerouting, extra hours,
                 failure causes per plan
  5 double       steps 1 to 4 and the figure twice, results compared byte
                 for byte (the default)

Step 1 records, for every hour,

  * the identities (u, v, key) of the road edges removed by the fire,
  * every routed settlement's path as a list of edges,
  * the eligible destinations and, separately, the destination candidates
    before the clearance filter (needed later to split destination failures
    into "became at risk" and "too close to the exposure zone"),

and it checks, hour by hour, that

  * the removed-edge count equals the stored `edges_removed`,
  * status, destination and route length of every at-risk settlement equal the
    stored values in `timestep_evacuation.gpkg`,
  * the independent path search (friction_graph + nearest_refuge called
    directly) reaches the same destination and length as route_to_refuges.

It also counts route hops where parallel edges exist and the two key rules
used inside WFEDS disagree: Dijkstra picks the parallel edge with the lowest
friction cost, while the stored geometry and length come from the shortest
parallel edge. Where they differ, "the edge a route uses" is not unique.

The destination clearance is a parameter (default 500 m, the WFEDS value) so
the threshold sensitivity is the same code with another value. WFEDS reads it
from the module constant `evacuate_routes.SAFE_MARGIN_M`; it is set there for
the duration of a run and restored afterwards. At 500 m nothing changes.

Outputs (git-ignored, under DATA_DIR):
    Exports/static_vs_dynamic/<run>_<clearance>m_<timestamp>/
        reconstruction.json, agreement.json      step 1
        static_plans.csv, settlement_hours.csv,
        static_summary_by_hour.csv               step 2
        consistency.json                         step 3
        indicators_*.csv, preserved_*.csv,
        temporal_by_settlement.csv,
        by_hours_since_baseline.csv,
        failure_causes*.csv, subgroup_summary.csv,
        preserved_by_hour_subgroup.csv,
        never_routed.csv                         step 4
        static_vs_dynamic_failures.png,
        double_run.json                          step 5
        provenance*.json                         inputs, parameters, code, libraries

Run (from the repository root):
    python scripts/validation/static_vs_dynamic.py
    python scripts/validation/static_vs_dynamic.py --run north_evia_2021_validation --clearance 250
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cell2fire"))

from _paths import DATA_DIR                                            # noqa: E402

RUNS_DIR = DATA_DIR / "Fire" / "cell2fire" / "runs"
EXPORTS_DIR = DATA_DIR / "Exports" / "static_vs_dynamic"
DEFAULT_RUN = "north_evia_2021_validation"
DEFAULT_CLEARANCE_M = 500.0
LENGTH_TOL_KM = 0.011            # stored route_km is rounded to 0.01 km
COORD_DECIMALS = 1               # settlement identity uses coordinates to 0.1 m


# --- Pure helpers (no data access; covered by tests) -------------------------
def settlement_id(name, x, y):
    """Stable identity of a settlement: name plus coordinates to 0.1 m."""
    return f"{name}@{x:.{COORD_DECIMALS}f},{y:.{COORD_DECIMALS}f}"


def assert_unique_ids(ids):
    """Raise if two settlements share an identity."""
    seen, dup = set(), set()
    for i in ids:
        (dup if i in seen else seen).add(i)
    if dup:
        raise ValueError(f"settlement identities are not unique: {sorted(dup)}")


def path_edges(graph, node_path, weight):
    """Edges (u, v, key) along a node path, choosing among parallel edges the
    one with the lowest `weight`, as networkx's Dijkstra and osmnx do."""
    edges = []
    for u, v in zip(node_path, node_path[1:]):
        keys = graph[u][v]
        edges.append((u, v, min(keys, key=lambda k: keys[k][weight])))
    return edges


def parallel_key_conflicts(graph, node_path, weight_a, weight_b):
    """Hops of a path that have parallel edges and where the two weights pick
    different keys. Returns a list of (u, v, key_a, key_b)."""
    out = []
    for u, v in zip(node_path, node_path[1:]):
        keys = graph[u][v]
        if len(keys) < 2:
            continue
        ka = min(keys, key=lambda k: keys[k][weight_a])
        kb = min(keys, key=lambda k: keys[k][weight_b])
        if ka != kb:
            out.append((u, v, ka, kb))
    return out


def state_differences(stored, new, full=True):
    """Differences between stored and recomputed per-settlement states of one
    hour. Both map settlement_id -> (status, destination, route_km).

    full=True   (the clearance the run was made with): the at-risk set, every
                status, and destination and length of every routed settlement
                must agree.
    full=False  (another clearance): only what the clearance cannot change must
                agree - the at-risk set and which settlements are impacted.
                Routed or cut_off, destinations and lengths may differ.
    Returns a list of (settlement_id, stored_value, new_value)."""
    diffs = []
    for sid in sorted(set(stored) | set(new)):
        a, b = stored.get(sid), new.get(sid)
        if a is None or b is None:
            diffs.append((sid, a, b))
        elif full and (a[0] != b[0] or (a[0] == "ok" and (
                a[1] != b[1] or abs(a[2] - b[2]) > LENGTH_TOL_KM))):
            diffs.append((sid, a, b))
        elif not full and (a[0] == "impacted") != (b[0] == "impacted"):
            diffs.append((sid, a, b))
    return diffs


def removed_edges(graph, cut_graph):
    """Edge identities present in `graph` and absent from `cut_graph`."""
    return set(graph.edges(keys=True)) - set(cut_graph.edges(keys=True))


def static_plans(hours):
    """The static plan of every settlement that is ever routed.

    The plan is the route and destination of the first hour in which the
    settlement is both at risk and routed (status "ok"), held fixed afterwards.
    Subgroup A: routed already at the first stored hour. Subgroup B: routed
    first at a later hour. Returns {settlement_id: plan}, plus the sorted list
    of settlements that are at risk at some hour but never routed."""
    first_hour = hours[0]["period"]
    plans, ever_at_risk = {}, set()
    for h in hours:
        ever_at_risk |= set(h["status"])
        for sid, route in h["routes"].items():
            if sid not in plans:
                plans[sid] = dict(
                    baseline_hour=h["period"],
                    subgroup="A" if h["period"] == first_hour else "B",
                    dest_id=route["dest_id"],
                    dest_name=route["dest_name"],
                    length_km=route["length_km"],
                    edges=[tuple(e) for e in route["edges"]],
                )
    never_routed = sorted(ever_at_risk - set(plans))
    return plans, never_routed


def static_status(hours, plans):
    """One row per settlement with a static plan and per hour from its
    baseline hour on: the dynamic WFEDS state, whether the settlement is in the
    comparable set, and whether the frozen plan has failed and why.

    Comparable: the plan exists (hour >= baseline), the settlement is at risk
    and it is not impacted (dynamic status "ok" or "cut_off").

    Static failure causes, recorded independently (both may hold):
      edge         an edge of the frozen route is removed this hour
      destination  the frozen destination is not eligible this hour, split into
                   dest_not_candidate  it left the destination pool (official
                                       settlements leave once at risk)
                   dest_within_clearance  still a candidate, but within the
                                       clearance of the exposure zone
    """
    rows = []
    for h in hours:
        t = h["period"]
        removed = {tuple(e) for e in h["removed"]}
        candidates, eligible = set(h["candidate_ids"]), set(h["eligible_ids"])
        for sid in sorted(plans):
            p = plans[sid]
            if t < p["baseline_hour"]:
                continue
            dyn = h["status"].get(sid)                    # None: not at risk this hour
            cut_edges = [e for e in p["edges"] if e in removed]
            dest_ok = p["dest_id"] in eligible
            not_cand = (not dest_ok) and p["dest_id"] not in candidates
            dyn_route = h["routes"].get(sid)
            rows.append(dict(
                settlement_id=sid,
                subgroup=p["subgroup"],
                baseline_hour=p["baseline_hour"],
                hour=t,
                hours_since_baseline=t - p["baseline_hour"],
                dynamic_status=dyn if dyn is not None else "not_at_risk",
                comparable=dyn in ("ok", "cut_off"),
                static_failed=bool(cut_edges) or not dest_ok,
                fail_edge=bool(cut_edges),
                n_cut_edges=len(cut_edges),
                fail_destination=not dest_ok,
                dest_not_candidate=not_cand,
                dest_within_clearance=(not dest_ok) and not not_cand,
                static_dest_id=p["dest_id"],
                static_length_km=p["length_km"],
                dynamic_dest_id=dyn_route["dest_id"] if dyn_route else None,
                dynamic_length_km=dyn_route["length_km"] if dyn_route else None,
            ))
    return rows


def consistency_checks(hours, plans, rows):
    """The protocol's consistency checks (supervisor, 2026-11-23, section 5).

    initial_agreement   at its baseline hour a frozen plan passes its own
                        failure test: no removed edge, destination eligible.
                        (Route and destination equal the dynamic ones there by
                        construction, so the failure test is what is checked.)
    loss_of_access      a comparable settlement that is cut_off in the dynamic
                        run cannot keep a working static route.
    transitions         every routed -> cut_off transition between consecutive
                        hours shows a failed static route at the transition
                        hour, and a settlement still comparable at the last
                        hour after such a transition is a static failure there.
    cumulative          a failed static route stays failed later; any recovery
                        is listed with settlement, hour and cause, not assumed
                        to be an error.
    same_comparable_set both shares of an hour are counted on one set of rows.

    Returns a dict with one entry per check: `ok` and the offending items."""
    by = {(r["settlement_id"], r["hour"]): r for r in rows}
    last = hours[-1]["period"]
    out = {}

    bad = [sid for sid, p in plans.items() if by[(sid, p["baseline_hour"])]["static_failed"]]
    out["initial_agreement"] = dict(ok=not bad, checked=len(plans), violations=bad)

    bad = [(r["settlement_id"], r["hour"]) for r in rows
           if r["comparable"] and r["dynamic_status"] == "cut_off" and not r["static_failed"]]
    out["loss_of_access"] = dict(ok=not bad, checked=sum(r["comparable"] for r in rows), violations=bad)

    trans, bad = [], []
    for prev, cur in zip(hours, hours[1:]):
        for sid, st in cur["status"].items():
            if st == "cut_off" and prev["status"].get(sid) == "ok":
                trans.append((sid, cur["period"]))
                r = by.get((sid, cur["period"]))
                if r is None or not r["static_failed"]:
                    bad.append((sid, cur["period"], "static route not failed at transition"))
                end = by.get((sid, last))
                if end is not None and end["comparable"] and not end["static_failed"]:
                    bad.append((sid, last, "not a static failure at the last hour"))
    out["transitions"] = dict(ok=not bad, n_transitions=len(trans),
                              n_settlements=len({s for s, _ in trans}),
                              transitions=trans, violations=bad)

    recov = []
    for sid in plans:
        seq = sorted((r for r in rows if r["settlement_id"] == sid), key=lambda r: r["hour"])
        for a, b in zip(seq, seq[1:]):
            if a["static_failed"] and not b["static_failed"]:
                recov.append(dict(settlement_id=sid, hour=b["hour"],
                                  was_edge=a["fail_edge"], was_destination=a["fail_destination"]))
    out["cumulative"] = dict(ok=not recov, recoveries=recov)

    dyn_recov = []
    for sid in plans:
        seq = sorted((r for r in rows if r["settlement_id"] == sid), key=lambda r: r["hour"])
        for a, b in zip(seq, seq[1:]):
            if a["dynamic_status"] == "cut_off" and b["dynamic_status"] == "ok":
                dyn_recov.append(dict(settlement_id=sid, hour=b["hour"]))
    out["dynamic_recoveries"] = dict(ok=True, note="recorded, not a violation", items=dyn_recov)

    keys = [(r["settlement_id"], r["hour"]) for r in rows]
    out["same_comparable_set"] = dict(ok=len(keys) == len(set(keys)),
                                      note="one row per settlement and hour; both shares count the same rows")

    out["all_ok"] = all(v["ok"] for v in out.values() if isinstance(v, dict))
    return out


def _share(n, d):
    return round(n / d, 3) if d else None


CAUSE_GROUPS = ("road_only", "destination_only", "both", "none")
FIRST_CAUSES = ("road", "destination", "both_same_hour", "none")


def failure_causes(rows, plans):
    """Why each static plan failed by the last hour (supervisor, 2026-12-03).

    Every row of a plan counts, from its baseline hour to the last hour,
    whatever the settlement's dynamic state, because the question is about
    the frozen plan itself. Per plan:

      cause_by_end    which mechanisms have failed the plan by the last hour:
                      road_only, destination_only, both or none
      first_cause     the cause at the first failed hour: road, destination,
                      or both_same_hour when both hold in that hour
      first_destination_reason  at the first destination failure, whether the
                      destination had left the candidate pool (not_candidate)
                      or was still a candidate within the clearance
                      (within_clearance)

    The summary counts both classifications for A, B and all plans, so the
    initial cause stays apart from everything that has contributed by the end.
    Returns dict(by_plan=[...], summary=[...])."""
    by_plan = []
    for sid in sorted(plans):
        seq = sorted((r for r in rows if r["settlement_id"] == sid), key=lambda r: r["hour"])
        first_fail = next((r for r in seq if r["static_failed"]), None)
        first_edge = next((r["hour"] for r in seq if r["fail_edge"]), None)
        first_dest = next((r for r in seq if r["fail_destination"]), None)
        edge, dest = first_edge is not None, first_dest is not None
        if first_fail is None:
            first_cause = "none"
        elif first_fail["fail_edge"] and first_fail["fail_destination"]:
            first_cause = "both_same_hour"
        else:
            first_cause = "road" if first_fail["fail_edge"] else "destination"
        reason = None
        if dest:
            reason = "not_candidate" if first_dest["dest_not_candidate"] else "within_clearance"
        by_plan.append(dict(
            settlement_id=sid, subgroup=plans[sid]["subgroup"],
            baseline_hour=plans[sid]["baseline_hour"],
            cause_by_end="both" if edge and dest else "road_only" if edge
            else "destination_only" if dest else "none",
            first_failure_hour=first_fail["hour"] if first_fail else None,
            first_cause=first_cause,
            first_road_hour=first_edge,
            first_destination_hour=first_dest["hour"] if dest else None,
            first_destination_reason=reason,
            comparable_at_end=seq[-1]["comparable"] if seq else None,
        ))

    summary = []
    for g, sel in (("A", lambda p: p["subgroup"] == "A"), ("B", lambda p: p["subgroup"] == "B"),
                   ("all", lambda p: True)):
        sub = [p for p in by_plan if sel(p)]
        rec = {"group": g, "plans": len(sub)}
        rec.update({f"by_end_{c}": sum(p["cause_by_end"] == c for p in sub) for c in CAUSE_GROUPS})
        rec.update({f"first_{c}": sum(p["first_cause"] == c for p in sub) for c in FIRST_CAUSES})
        summary.append(rec)
    return dict(by_plan=by_plan, summary=summary)


def indicators(rows, plans, population=None, block=3):
    """The protocol's indicators (supervisor, 2026-11-23, section 4).

    Returns a dict of tables (lists of dicts):
      by_hour          a) static failures against dynamic cut_off on the
                          comparable set, for A, B and all, with denominators
      by_block         a) the same at the end of each `block`-hour period
                          (the state at that hour, not new failures within it)
      preserved        b) comparable settlement-hours where the static route
                          has failed but WFEDS still routes, with the kind of
                          change and the signed delta L = dynamic - static km
      by_hour_preserved b) per-hour counts of a), split by kind, with the known
                          population and the number of unknown populations
      temporal         c) per settlement: first static failure hour, first
                          dynamic cut_off hour, the difference, and censoring
      since_baseline   e) failure counts by hours since the settlement's own
                          baseline hour (optional in the protocol)
      causes, causes_summary  failure causes per plan, see failure_causes()
      subgroup_summary, preserved_by_hour_subgroup  b) and c) for A, B and all,
                          see subgroup_indicators()

    `population` maps settlement_id -> known population or None. Missing
    values are counted as unknown, never as zero."""
    population = population or {}
    hours = sorted({r["hour"] for r in rows})
    groups = {"A": lambda r: r["subgroup"] == "A", "B": lambda r: r["subgroup"] == "B",
              "all": lambda r: True}

    by_hour = []
    for t in hours:
        rec = {"hour": t}
        comp = [r for r in rows if r["hour"] == t and r["comparable"]]
        for g, sel in groups.items():
            sub = [r for r in comp if sel(r)]
            n, fs, co = len(sub), sum(r["static_failed"] for r in sub), \
                sum(r["dynamic_status"] == "cut_off" for r in sub)
            rec.update({f"{g}_n": n, f"{g}_static_failed": fs, f"{g}_static_share": _share(fs, n),
                        f"{g}_dynamic_cut_off": co, f"{g}_dynamic_share": _share(co, n)})
        rec["all_fail_edge"] = sum(r["fail_edge"] for r in comp)
        rec["all_fail_destination"] = sum(r["fail_destination"] for r in comp)
        by_hour.append(rec)
    by_block = [r for r in by_hour if r["hour"] > 0 and r["hour"] % block == 0]

    preserved = []
    for r in rows:
        if r["comparable"] and r["static_failed"] and r["dynamic_status"] == "ok":
            same = r["dynamic_dest_id"] == r["static_dest_id"]
            preserved.append(dict(
                settlement_id=r["settlement_id"], subgroup=r["subgroup"], hour=r["hour"],
                kind="same_destination_new_route" if same else "changed_destination",
                fail_edge=r["fail_edge"], fail_destination=r["fail_destination"],
                static_dest_id=r["static_dest_id"], dynamic_dest_id=r["dynamic_dest_id"],
                static_length_km=r["static_length_km"], dynamic_length_km=r["dynamic_length_km"],
                delta_length_km=round(r["dynamic_length_km"] - r["static_length_km"], 3),
                population=population.get(r["settlement_id"]),
            ))
    by_hour_preserved = []
    for t in hours:
        sub = [p for p in preserved if p["hour"] == t]
        known = [p["population"] for p in sub if p["population"] is not None]
        by_hour_preserved.append(dict(
            hour=t, preserved=len(sub),
            same_destination_new_route=sum(p["kind"] == "same_destination_new_route" for p in sub),
            changed_destination=sum(p["kind"] == "changed_destination" for p in sub),
            population_known=sum(known), population_unknown=len(sub) - len(known),
            delta_km_min=min((p["delta_length_km"] for p in sub), default=None),
            delta_km_max=max((p["delta_length_km"] for p in sub), default=None),
        ))

    temporal = []
    last = hours[-1]
    for sid in sorted(plans):
        seq = sorted((r for r in rows if r["settlement_id"] == sid), key=lambda r: r["hour"])
        f_static = next((r["hour"] for r in seq if r["static_failed"]), None)
        f_dyn = next((r["hour"] for r in seq if r["dynamic_status"] == "cut_off"), None)
        impacted = next((r["hour"] for r in seq if r["dynamic_status"] == "impacted"), None)
        temporal.append(dict(
            settlement_id=sid, subgroup=plans[sid]["subgroup"],
            baseline_hour=plans[sid]["baseline_hour"],
            first_static_failure=f_static, first_dynamic_cut_off=f_dyn,
            extra_hours=(f_dyn - f_static) if (f_static is not None and f_dyn is not None) else None,
            static_no_observed_failure=f_static is None,
            dynamic_right_censored=f_dyn is None,
            first_impacted=impacted,
            censored_at=last if f_dyn is None else None,
            population=population.get(sid),
        ))

    since = []
    comp_all = [r for r in rows if r["comparable"]]
    for k in sorted({r["hours_since_baseline"] for r in comp_all}):
        sub = [r for r in comp_all if r["hours_since_baseline"] == k]
        since.append(dict(hours_since_baseline=k, n=len(sub),
                          static_failed=sum(r["static_failed"] for r in sub),
                          dynamic_cut_off=sum(r["dynamic_status"] == "cut_off" for r in sub)))

    causes = failure_causes(rows, plans)
    groups = subgroup_indicators(hours, plans, preserved, temporal, population)
    return dict(by_hour=by_hour, by_block=by_block, preserved=preserved,
                by_hour_preserved=by_hour_preserved, temporal=temporal, since_baseline=since,
                causes=causes["by_plan"], causes_summary=causes["summary"],
                subgroup_summary=groups["summary"], preserved_by_hour_subgroup=groups["by_hour"])


def _population_of(ids, population):
    known = [population.get(s) for s in ids if population.get(s) is not None]
    return sum(known), len(ids) - len(known)


def subgroup_indicators(hours, plans, preserved, temporal, population):
    """Indicators b) and c) for subgroups A, B and all (supervisor, 2026-12-03;
    indicator a) is already split in by_hour).

    summary   one row per group: plans and their known population (unknown
              values counted apart, never as zero); b) settlement-hours and
              settlements with access kept by rerouting, the most in one hour,
              first and last such hour, kinds of change, delta L range and the
              known population of the settlements concerned; c) the extra hours
              where both failure hours are observed, and the censored cases
    by_hour   b) per hour, settlements with access kept in A and in B"""
    sel = {"A": lambda s: plans[s]["subgroup"] == "A", "B": lambda s: plans[s]["subgroup"] == "B",
           "all": lambda s: True}
    summary = []
    for g, keep in sel.items():
        ids = [s for s in sorted(plans) if keep(s)]
        pres = [p for p in preserved if keep(p["settlement_id"])]
        kept_ids = sorted({p["settlement_id"] for p in pres})
        per_hour = [sum(p["hour"] == t for p in pres) for t in hours]
        kept_hours = [t for t, n in zip(hours, per_hour) if n]
        temp = [x for x in temporal if keep(x["settlement_id"])]
        extra = sorted(x["extra_hours"] for x in temp if x["extra_hours"] is not None)
        pop_known, pop_unknown = _population_of(ids, population)
        kept_known, kept_unknown = _population_of(kept_ids, population)
        summary.append(dict(
            group=g, plans=len(ids), population_known=pop_known, population_unknown=pop_unknown,
            kept_settlement_hours=len(pres), kept_settlements=len(kept_ids),
            kept_max_per_hour=max(per_hour, default=0),
            kept_first_hour=min(kept_hours, default=None), kept_last_hour=max(kept_hours, default=None),
            kept_same_destination_new_route=sum(p["kind"] == "same_destination_new_route" for p in pres),
            kept_changed_destination=sum(p["kind"] == "changed_destination" for p in pres),
            kept_delta_km_min=min((p["delta_length_km"] for p in pres), default=None),
            kept_delta_km_max=max((p["delta_length_km"] for p in pres), default=None),
            kept_population_known=kept_known, kept_population_unknown=kept_unknown,
            both_failure_hours_observed=len(extra),
            gaining_hours=sum(e > 0 for e in extra),
            extra_hours=" ".join(map(str, extra)),
            static_no_observed_failure=sum(x["static_no_observed_failure"] for x in temp),
            dynamic_right_censored=sum(x["dynamic_right_censored"] for x in temp),
        ))
    by_hour = [dict(hour=t, **{f"{g}_kept": sum(p["hour"] == t and sel[g](p["settlement_id"])
                                                 for p in preserved) for g in sel})
               for t in hours]
    return dict(summary=summary, by_hour=by_hour)


def never_routed_table(hours, never, population):
    """The settlements at risk that never get a route (supervisor, 2026-12-03):
    known population (None when missing), first at-risk hour, the dynamic
    states seen, and the first hour impacted, so that an impacted settlement
    is shown inside this group and not as a separate category."""
    out = []
    for sid in never:
        seq = [(h["period"], h["status"][sid]) for h in hours if sid in h["status"]]
        out.append(dict(
            settlement_id=sid, population=population.get(sid),
            first_at_risk_hour=seq[0][0] if seq else None,
            states=" ".join(sorted({st for _, st in seq})),
            first_impacted_hour=next((t for t, st in seq if st == "impacted"), None),
        ))
    return out


# --- Data-backed reconstruction ----------------------------------------------
def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parent, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def reconstruct(run_name=DEFAULT_RUN, clearance_m=DEFAULT_CLEARANCE_M):
    """Re-solve every stored hour and compare with the stored outputs.

    Returns (hours, agreement): `hours` is a list of per-hour reconstruction
    records, `agreement` a dict of per-hour checks plus an overall verdict."""
    import geopandas as gpd
    import osmnx as ox

    import evacuate_routes as er
    from evacuation import NAME_COL, exposure_for_fire
    from route_shortest_path import WEIGHT as LENGTH_WEIGHT, load_graph
    from route_with_fire import ANALYSIS_CRS, buffer_width_grid
    from settlements import load_atrisk

    run_dir = RUNS_DIR / run_name
    perims = (gpd.read_file(run_dir / "perimeters.geojson").to_crs(ANALYSIS_CRS)
              .sort_values("period").reset_index(drop=True))
    summary = {s["period"]: s for s in json.loads((run_dir / "timestep_summary.json")
                                                  .read_text(encoding="utf-8"))}
    stored = gpd.read_file(run_dir / "timestep_evacuation.gpkg", layer="at_risk").to_crs(ANALYSIS_CRS)

    atrisk = load_atrisk()
    assert_unique_ids(settlement_id(r[NAME_COL], r.geometry.x, r.geometry.y)
                      for _, r in atrisk.iterrows())
    width, grid = buffer_width_grid()
    graph = load_graph()

    saved_margin = er.SAFE_MARGIN_M
    # The stored run was made with the WFEDS clearance. Only then can its states
    # and destinations be compared one to one; at other clearances only what does
    # not depend on the clearance is compared (see state_differences).
    full_agreement = float(clearance_m) == float(saved_margin)
    er.SAFE_MARGIN_M = float(clearance_m)
    try:
        hours, checks = [], []
        for _, p in perims.iterrows():
            t = int(p["period"])
            scen = exposure_for_fire(p.geometry, atrisk, width, grid)
            res = er.route_to_refuges(scen, graph=graph)
            iz = res.in_zone

            # Independent path search with the same functions, called directly.
            gf, n_removed = er.friction_graph(graph, p.geometry)
            gone = removed_edges(graph, gf)
            ref_nodes = er.snap_nodes(gf, res.safe_ref)
            ref_set = set(ref_nodes)

            candidates, _, _ = er.refuge_candidates(scen.safe)
            cand_ids = sorted({settlement_id(r["name"], r.geometry.x, r.geometry.y)
                               for _, r in candidates.iterrows()})
            elig_ids = sorted({settlement_id(r["name"], r.geometry.x, r.geometry.y)
                               for _, r in res.safe_ref.iterrows()})

            routes, path_mismatch, conflicts = {}, [], []
            threatened = iz[iz["status"] == "ok"]
            o_nodes = (list(ox.distance.nearest_nodes(gf, X=threatened.geometry.x.values,
                                                      Y=threatened.geometry.y.values))
                       if len(threatened) else [])
            for (i, row), o_node in zip(threatened.iterrows(), o_nodes):
                sid = settlement_id(row[NAME_COL], row.geometry.x, row.geometry.y)
                best = er.nearest_refuge(gf, int(o_node), ref_set)
                if best is None:
                    path_mismatch.append((sid, "no path found independently"))
                    continue
                r_node, cost, node_path = best
                dest = res.safe_ref.loc[ref_nodes[r_node]]
                _line, length_m, _crs, _n = er.route_to_line(gf, node_path)
                if dest["name"] != row["refuge"] or abs(length_m / 1000 - row["route_km"]) > LENGTH_TOL_KM:
                    path_mismatch.append((sid, f"{dest['name']} {length_m / 1000:.3f} km vs "
                                               f"{row['refuge']} {row['route_km']} km"))
                conf = parallel_key_conflicts(gf, node_path, er.EVAC_WEIGHT, LENGTH_WEIGHT)
                conflicts += [(sid, *c) for c in conf]
                routes[sid] = dict(
                    origin_node=int(o_node),
                    dest_node=int(r_node),
                    dest_id=settlement_id(dest["name"], dest.geometry.x, dest.geometry.y),
                    dest_name=str(dest["name"]),
                    length_km=round(length_m / 1000, 4),
                    cost=round(float(cost), 3),
                    edges=[list(map(int, e)) for e in path_edges(gf, node_path, er.EVAC_WEIGHT)],
                )

            status = {settlement_id(r[NAME_COL], r.geometry.x, r.geometry.y): str(r["status"])
                      for _, r in iz.iterrows()}

            # Agreement with what the run stored for this hour.
            s = stored[stored["period"] == t]
            st_state = {settlement_id(r[NAME_COL], r.geometry.x, r.geometry.y):
                        (str(r["status"]), r["refuge"], r["route_km"]) for _, r in s.iterrows()}
            new_state = {settlement_id(r[NAME_COL], r.geometry.x, r.geometry.y):
                         (str(r["status"]), r["refuge"], r["route_km"]) for _, r in iz.iterrows()}
            state_diff = state_differences(st_state, new_state, full=full_agreement)

            stored_removed = summary[t]["edges_removed"]
            checks.append(dict(
                period=t,
                removed_count=n_removed,
                removed_identities=len(gone),
                stored_removed=stored_removed,
                removed_ok=(n_removed == len(gone) == stored_removed),
                state_diffs=state_diff,
                path_mismatches=path_mismatch,
                parallel_key_conflicts=conflicts,
            ))
            hours.append(dict(
                period=t,
                time_utc=summary[t]["time_utc"],
                removed=sorted([list(map(int, e)) for e in gone]),
                status=status,
                routes=routes,
                candidate_ids=cand_ids,
                eligible_ids=elig_ids,
            ))
            print(f"hour {t:>2}: removed {n_removed} (stored {stored_removed}), "
                  f"state diffs {len(state_diff)}, path mismatches {len(path_mismatch)}, "
                  f"parallel-key conflicts {len(conflicts)}", flush=True)
    finally:
        er.SAFE_MARGIN_M = saved_margin

    # Cumulativeness of removed edges by identity.
    not_cumulative = []
    for prev, cur in zip(hours, hours[1:]):
        back = {tuple(e) for e in prev["removed"]} - {tuple(e) for e in cur["removed"]}
        if back:
            not_cumulative.append(dict(period=cur["period"], returned=sorted(back)))

    ok = (all(c["removed_ok"] and not c["state_diffs"] and not c["path_mismatches"] for c in checks)
          and len(hours) == len(summary))
    agreement = dict(
        run=run_name,
        clearance_m=float(clearance_m),
        stored_clearance_m=float(saved_margin),
        agreement_mode="full" if full_agreement else "clearance-independent only",
        hours=len(hours),
        stored_hours=len(summary),
        all_agree=ok,
        removed_cumulative=not not_cumulative,
        not_cumulative=not_cumulative,
        hours_with_parallel_key_conflicts=[c["period"] for c in checks if c["parallel_key_conflicts"]],
        checks=checks,
    )
    return hours, agreement


def provenance(run_name, clearance_m):
    import geopandas
    import networkx
    import osmnx
    import pandas
    import shapely

    run_dir = RUNS_DIR / run_name
    inputs = ["perimeters.geojson", "timestep_summary.json", "timestep_evacuation.gpkg"]
    return dict(
        created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        step="1 reconstruction and agreement",
        run=run_name,
        clearance_m=float(clearance_m),
        inputs={name: _sha256(run_dir / name) for name in inputs},
        code={"static_vs_dynamic.py": _sha256(Path(__file__)), "git_commit": _git_commit()},
        python=platform.python_version(),
        libraries={m.__name__: m.__version__ for m in (geopandas, networkx, osmnx, pandas, shapely)},
    )


def _latest_folder(run_name, clearance_m):
    found = sorted(EXPORTS_DIR.glob(f"{run_name}_{int(clearance_m)}m_*"))
    if not found:
        raise SystemExit(f"no step-1 output for {run_name} at {int(clearance_m)} m; run step 1 first")
    return found[-1]


def write_csv(path, rows, columns):
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c) for c in columns})


def run_static(folder):
    """Step 2: static plans and per-hour static failures, from a step-1 folder."""
    hours = json.loads((folder / "reconstruction.json").read_text(encoding="utf-8"))
    agreement = json.loads((folder / "agreement.json").read_text(encoding="utf-8"))
    if not agreement["all_agree"]:
        raise SystemExit("step 1 did not agree with the stored run; step 2 refused")

    plans, never_routed = static_plans(hours)
    rows = static_status(hours, plans)

    plan_rows = [dict(settlement_id=sid, subgroup=p["subgroup"], baseline_hour=p["baseline_hour"],
                      dest_id=p["dest_id"], length_km=p["length_km"], n_edges=len(p["edges"]))
                 for sid, p in sorted(plans.items())]
    plan_rows += [dict(settlement_id=sid, subgroup="never_routed") for sid in never_routed]
    write_csv(folder / "static_plans.csv", plan_rows,
              ["settlement_id", "subgroup", "baseline_hour", "dest_id", "length_km", "n_edges"])
    write_csv(folder / "settlement_hours.csv", rows, list(rows[0]))

    summary = []
    for h in hours:
        comp = [r for r in rows if r["hour"] == h["period"] and r["comparable"]]
        summary.append(dict(
            hour=h["period"],
            comparable=len(comp),
            static_failed=sum(r["static_failed"] for r in comp),
            fail_edge=sum(r["fail_edge"] for r in comp),
            fail_destination=sum(r["fail_destination"] for r in comp),
            fail_edge_only=sum(r["fail_edge"] and not r["fail_destination"] for r in comp),
            fail_destination_only=sum(r["fail_destination"] and not r["fail_edge"] for r in comp),
            dest_not_candidate=sum(r["dest_not_candidate"] for r in comp),
            dest_within_clearance=sum(r["dest_within_clearance"] for r in comp),
            dynamic_cut_off=sum(r["dynamic_status"] == "cut_off" for r in comp),
        ))
    write_csv(folder / "static_summary_by_hour.csv", summary, list(summary[0]))
    (folder / "provenance_step2.json").write_text(json.dumps(dict(
        created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        step="2 static plans and failures",
        reconstruction_sha256=_sha256(folder / "reconstruction.json"),
        code={"static_vs_dynamic.py": _sha256(Path(__file__)), "git_commit": _git_commit()},
    ), indent=1), encoding="utf-8")

    n_a = sum(p["subgroup"] == "A" for p in plans.values())
    print(f"static plans: {len(plans)} (A {n_a}, B {len(plans) - n_a}), never routed: {len(never_routed)}")
    print("hour comparable static_failed (edge / dest / edge-only / dest-only | not-cand / clearance) dynamic_cut_off")
    for s in summary:
        print(f"{s['hour']:>4} {s['comparable']:>10} {s['static_failed']:>13} "
              f"({s['fail_edge']} / {s['fail_destination']} / {s['fail_edge_only']} / "
              f"{s['fail_destination_only']} | {s['dest_not_candidate']} / {s['dest_within_clearance']}) "
              f"{s['dynamic_cut_off']:>8}")
    print(f"written to {folder.relative_to(DATA_DIR)}")
    return 0


def run_checks(folder):
    """Step 3: the protocol's consistency checks, from a step-1 folder."""
    hours = json.loads((folder / "reconstruction.json").read_text(encoding="utf-8"))
    plans, _ = static_plans(hours)
    rows = static_status(hours, plans)
    res = consistency_checks(hours, plans, rows)
    res["reconstruction_sha256"] = _sha256(folder / "reconstruction.json")
    res["code"] = {"static_vs_dynamic.py": _sha256(Path(__file__)), "git_commit": _git_commit()}
    (folder / "consistency.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")

    for name in ("initial_agreement", "loss_of_access", "transitions", "cumulative", "same_comparable_set"):
        c = res[name]
        extra = ""
        if name == "transitions":
            extra = f" ({c['n_transitions']} transitions, {c['n_settlements']} settlements)"
        if name in ("initial_agreement", "loss_of_access"):
            extra = f" ({c['checked']} checked)"
        issues = c.get("violations", c.get("recoveries", []))
        print(f"{name:<20} {'OK' if c['ok'] else 'FAILED'}{extra}"
              + (f"  issues: {issues}" if issues else ""))
    print(f"dynamic recoveries (cut_off -> ok), recorded: {res['dynamic_recoveries']['items']}")
    print(f"all checks ok: {res['all_ok']}   written to {folder.relative_to(DATA_DIR)}")
    return 0 if res["all_ok"] else 1


def _population():
    """Known population per settlement identity (None when missing)."""
    import math

    from evacuation import NAME_COL, POP_COL
    from settlements import load_atrisk
    out = {}
    for _, r in load_atrisk().iterrows():
        v = r[POP_COL]
        known = v is not None and not (isinstance(v, float) and math.isnan(v))
        out[settlement_id(r[NAME_COL], r.geometry.x, r.geometry.y)] = int(v) if known else None
    return out


def run_indicators(folder):
    """Step 4: the protocol's indicators, from a step-1 folder whose step-3
    checks passed."""
    hours = json.loads((folder / "reconstruction.json").read_text(encoding="utf-8"))
    cons = folder / "consistency.json"
    if not cons.exists() or not json.loads(cons.read_text(encoding="utf-8"))["all_ok"]:
        raise SystemExit("step 3 has not passed for this folder; step 4 refused")
    plans, never = static_plans(hours)
    rows = static_status(hours, plans)
    population = _population()
    ind = indicators(rows, plans, population)
    ind["never_routed"] = never_routed_table(hours, never, population)
    files = dict(by_hour="indicators_by_hour.csv", by_block="indicators_by_3h.csv",
                 preserved="preserved_access.csv", by_hour_preserved="preserved_by_hour.csv",
                 temporal="temporal_by_settlement.csv", since_baseline="by_hours_since_baseline.csv",
                 causes="failure_causes.csv", causes_summary="failure_causes_summary.csv",
                 subgroup_summary="subgroup_summary.csv",
                 preserved_by_hour_subgroup="preserved_by_hour_subgroup.csv",
                 never_routed="never_routed.csv")
    for key, name in files.items():
        if ind[key]:
            write_csv(folder / name, ind[key], list(ind[key][0]))
    (folder / "provenance_step4.json").write_text(json.dumps(dict(
        created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        step="4 indicators",
        reconstruction_sha256=_sha256(folder / "reconstruction.json"),
        code={"static_vs_dynamic.py": _sha256(Path(__file__)), "git_commit": _git_commit()},
    ), indent=1), encoding="utf-8")

    print("a) end of each 3-hour block: all n | static failed | dynamic cut_off   (A | B)")
    for r in ind["by_block"]:
        print(f"  h{r['hour']:>2}: {r['all_n']:>2} | {r['all_static_failed']:>2} | {r['all_dynamic_cut_off']:>2}"
              f"   (A {r['A_static_failed']}/{r['A_dynamic_cut_off']} of {r['A_n']} | "
              f"B {r['B_static_failed']}/{r['B_dynamic_cut_off']} of {r['B_n']})")
    print("b) preserved by rerouting, per hour (same dest / changed dest; known pop, unknown; dL range km)")
    for r in ind["by_hour_preserved"]:
        if r["preserved"]:
            print(f"  h{r['hour']:>2}: {r['preserved']} ({r['same_destination_new_route']} / "
                  f"{r['changed_destination']}; {r['population_known']}, {r['population_unknown']}; "
                  f"{r['delta_km_min']} .. {r['delta_km_max']})")
    t = ind["temporal"]
    extra = [x["extra_hours"] for x in t if x["extra_hours"] is not None]
    print(f"c) settlements {len(t)}: both failure hours observed {len(extra)}, extra hours {sorted(extra)}; "
          f"dynamic right-censored {sum(x['dynamic_right_censored'] for x in t)}, "
          f"static no observed failure {sum(x['static_no_observed_failure'] for x in t)}")
    print("failure causes (by the last hour: road only / destination only / both / none; "
          "first cause: road / destination / both same hour / none)")
    for s in ind["causes_summary"]:
        print(f"  {s['group']:>3} ({s['plans']}): " + " / ".join(str(s[f'by_end_{c}']) for c in CAUSE_GROUPS)
              + "; " + " / ".join(str(s[f'first_{c}']) for c in FIRST_CAUSES))
    print("by subgroup: plans (population known, unknown) | kept: settlement-hours, settlements, "
          "max per hour, hours | extra hours")
    for s in ind["subgroup_summary"]:
        print(f"  {s['group']:>3}: {s['plans']} ({s['population_known']}, {s['population_unknown']}) | "
              f"{s['kept_settlement_hours']}, {s['kept_settlements']}, {s['kept_max_per_hour']}, "
              f"{s['kept_first_hour']}..{s['kept_last_hour']} | {s['extra_hours']}")
    nr = ind["never_routed"]
    known = [r["population"] for r in nr if r["population"] is not None]
    print(f"never routed: {len(nr)}, population known {sum(known)}, unknown {len(nr) - len(known)}, "
          f"impacted at some hour: {sum(r['first_impacted_hour'] is not None for r in nr)}")
    print(f"written to {folder.relative_to(DATA_DIR)}")
    return 0


def plot_failures(folder):
    """Static failures against dynamic cut_off per hour, as counts on the
    comparable set (the comparable set itself drawn as the denominator)."""
    import csv

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401  (MaxNLocator)

    with open(folder / "indicators_by_hour.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    h = [int(r["hour"]) for r in rows]
    n = [int(r["all_n"]) for r in rows]
    fs = [int(r["all_static_failed"]) for r in rows]
    co = [int(r["all_dynamic_cut_off"]) for r in rows]

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.step(h, n, where="mid", color="0.6", linestyle="--", label="Comparable settlements")
    ax.step(h, fs, where="mid", color="#b2182b", label="Static plan failed")
    ax.step(h, co, where="mid", color="#2166ac", label="Dynamic (WFEDS) cut_off")
    ax.fill_between(h, co, fs, step="mid", color="#b2182b", alpha=0.15, linewidth=0,
                    label="Access kept by rerouting")
    ax.set_xlabel("Simulation hour")
    ax.set_ylabel("Settlements")
    ax.set_xticks(range(0, max(h) + 1, 3))
    ax.set_ylim(0, max(n) + 2)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.grid(axis="y", color="0.9")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(folder / "static_vs_dynamic_failures.png", dpi=300)
    plt.close(fig)


def run_all(run_name, clearance_m, base=None):
    """Steps 1 to 4 and the figure into one new folder. Returns the folder."""
    hours, agreement = reconstruct(run_name, clearance_m)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    folder = (base or EXPORTS_DIR) / f"{run_name}_{int(clearance_m)}m_{stamp}"
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "reconstruction.json").write_text(json.dumps(hours, indent=1, default=str), encoding="utf-8")
    (folder / "agreement.json").write_text(json.dumps(agreement, indent=1, default=str), encoding="utf-8")
    (folder / "provenance.json").write_text(json.dumps(provenance(run_name, clearance_m), indent=1),
                                            encoding="utf-8")
    if not agreement["all_agree"]:
        raise SystemExit(f"step 1 disagrees with the stored run, see {folder.relative_to(DATA_DIR)}")
    run_static(folder)
    if run_checks(folder) != 0:
        raise SystemExit(f"step 3 checks failed, see {folder.relative_to(DATA_DIR)}")
    run_indicators(folder)
    plot_failures(folder)
    return folder


# Result files compared byte for byte between the two runs. Provenance files
# carry creation times and are compared without those fields.
RESULT_FILES = ("reconstruction.json", "agreement.json", "static_plans.csv", "settlement_hours.csv",
                "static_summary_by_hour.csv", "indicators_by_hour.csv", "indicators_by_3h.csv",
                "preserved_access.csv", "preserved_by_hour.csv", "temporal_by_settlement.csv",
                "by_hours_since_baseline.csv", "failure_causes.csv", "failure_causes_summary.csv",
                "subgroup_summary.csv", "preserved_by_hour_subgroup.csv", "never_routed.csv")


def compare_runs(a, b):
    """Byte comparison of the result files of two folders, plus consistency.json
    (which holds no timestamps). Returns a report dict."""
    files = {}
    for name in RESULT_FILES + ("consistency.json",):
        pa, pb = a / name, b / name
        if not (pa.exists() and pb.exists()):
            files[name] = dict(identical=pa.exists() == pb.exists(), note="absent in one or both")
            continue
        ha, hb = _sha256(pa), _sha256(pb)
        files[name] = dict(identical=ha == hb, sha256=ha if ha == hb else [ha, hb])
    return dict(run_a=a.name, run_b=b.name, identical=all(f["identical"] for f in files.values()),
                files=files)


def run_double(run_name, clearance_m, base=None, return_folders=False):
    """Step 5: the whole analysis twice, results compared byte for byte."""
    a = run_all(run_name, clearance_m, base)
    b = run_all(run_name, clearance_m, base)
    report = compare_runs(a, b)
    report["created_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for folder in (a, b):
        (folder / "double_run.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\ndouble run identical: {report['identical']}")
    for name, f in report["files"].items():
        if not f["identical"]:
            print(f"  DIFFERS: {name}")
    print(f"folders: {a.relative_to(DATA_DIR)} and {b.name}")
    if return_folders:
        return report["identical"], a, b
    return 0 if report["identical"] else 1


def plan_changes(plans_ref, plans_other):
    """How the static plans of another clearance differ from the reference
    clearance. Each kind of change is counted on its own:
      baseline_hour_changed   plan in both, frozen at a different hour
      destination_changed     plan in both, different destination
      same_destination_other_route  plan in both, same destination, other edges
      only_in_reference / only_in_other   plan in one clearance only
    Returns a dict of counts and the settlement lists."""
    both = sorted(set(plans_ref) & set(plans_other))
    out = dict(
        baseline_hour_changed=[s for s in both
                               if plans_ref[s]["baseline_hour"] != plans_other[s]["baseline_hour"]],
        destination_changed=[s for s in both if plans_ref[s]["dest_id"] != plans_other[s]["dest_id"]],
        same_destination_other_route=[s for s in both
                                      if plans_ref[s]["dest_id"] == plans_other[s]["dest_id"]
                                      and plans_ref[s]["edges"] != plans_other[s]["edges"]],
        only_in_reference=sorted(set(plans_ref) - set(plans_other)),
        only_in_other=sorted(set(plans_other) - set(plans_ref)),
    )
    out.update({f"n_{k}": len(v) for k, v in list(out.items())})
    return out


def _scenario(folder):
    hours = json.loads((folder / "reconstruction.json").read_text(encoding="utf-8"))
    plans, never = static_plans(hours)
    rows = static_status(hours, plans)
    cons = json.loads((folder / "consistency.json").read_text(encoding="utf-8"))
    return hours, plans, never, rows, cons


def plot_sensitivity(base, per_threshold):
    """One panel per clearance, in the form of the single-run figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(1, len(per_threshold), figsize=(3.2 * len(per_threshold), 3.4),
                             sharey=True)
    for ax, (c, by_hour) in zip(axes, per_threshold.items()):
        h = [r["hour"] for r in by_hour]
        n = [r["all_n"] for r in by_hour]
        fs = [r["all_static_failed"] for r in by_hour]
        co = [r["all_dynamic_cut_off"] for r in by_hour]
        ax.step(h, n, where="mid", color="0.6", linestyle="--", label="Comparable settlements")
        ax.step(h, fs, where="mid", color="#b2182b", label="Static plan failed")
        ax.step(h, co, where="mid", color="#2166ac", label="Dynamic (WFEDS) cut_off")
        ax.fill_between(h, co, fs, step="mid", color="#b2182b", alpha=0.15, linewidth=0,
                        label="Access kept by rerouting")
        ax.set_title(f"Clearance {int(c)} m", fontsize=10)
        ax.set_xticks(range(0, max(h) + 1, 6))
        ax.set_xlabel("Simulation hour")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y", color="0.9")
    axes[0].set_ylabel("Settlements")
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(base / "sensitivity_failures.png", dpi=300)
    plt.close(fig)


def run_sensitivity(run_name, clearances, reference=DEFAULT_CLEARANCE_M):
    """Experiment 2: every clearance as a self-contained scenario, each run
    twice, then compared with the reference clearance."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    base = EXPORTS_DIR / f"sensitivity_{run_name}_{stamp}"
    base.mkdir(parents=True, exist_ok=False)
    if reference not in clearances:
        raise SystemExit("the reference clearance must be among the clearances")

    folders, identical = {}, {}
    for c in clearances:
        same, a, _b = run_double(run_name, c, base, return_folders=True)
        folders[c], identical[c] = a, same
    if not all(identical.values()):
        raise SystemExit(f"a double run differed: {identical}")

    data = {c: _scenario(f) for c, f in folders.items()}
    common = sorted(set.intersection(*(set(d[1]) for d in data.values())))
    ref_plans = data[reference][1]

    summary, common_rows, per_threshold = [], [], {}
    for c, (hours, plans, never, rows, cons) in data.items():
        ind = indicators(rows, plans)
        per_threshold[c] = ind["by_hour"]
        pres = ind["by_hour_preserved"]
        kept_hours = [r["hour"] for r in pres if r["preserved"]]
        last = ind["by_hour"][-1]
        extra = sorted(x["extra_hours"] for x in ind["temporal"] if x["extra_hours"] is not None)
        ch = plan_changes(ref_plans, plans)
        summary.append(dict(
            clearance_m=int(c),
            static_plans=len(plans),
            subgroup_A=sum(p["subgroup"] == "A" for p in plans.values()),
            subgroup_B=sum(p["subgroup"] == "B" for p in plans.values()),
            never_routed=len(never),
            transitions_routed_to_cut_off=cons["transitions"]["n_transitions"],
            checks_all_ok=cons["all_ok"],
            max_kept_by_rerouting=max((r["preserved"] for r in pres), default=0),
            hours_with_access_kept=len(kept_hours),
            last_hour_with_access_kept=max(kept_hours, default=None),
            last_hour_comparable=last["all_n"],
            last_hour_static_failed=last["all_static_failed"],
            last_hour_dynamic_cut_off=last["all_dynamic_cut_off"],
            settlements_gaining_hours=sum(e > 0 for e in extra),
            extra_hours=" ".join(map(str, extra)),
            **{k: ch[k] for k in ch if k.startswith("n_")},
        ))
        sub_plans = {s: plans[s] for s in common}
        sub_ind = indicators([r for r in rows if r["settlement_id"] in common], sub_plans)
        for r in sub_ind["by_hour"]:
            common_rows.append(dict(clearance_m=int(c), hour=r["hour"], comparable=r["all_n"],
                                    static_failed=r["all_static_failed"],
                                    dynamic_cut_off=r["all_dynamic_cut_off"]))

    write_csv(base / "sensitivity_summary.csv", summary, list(summary[0]))
    write_csv(base / "sensitivity_common_subset_by_hour.csv", common_rows, list(common_rows[0]))
    changes = {int(c): plan_changes(ref_plans, data[c][1]) for c in clearances}
    (base / "sensitivity_plan_changes.json").write_text(json.dumps(changes, indent=1), encoding="utf-8")
    plot_sensitivity(base, per_threshold)
    (base / "provenance_sensitivity.json").write_text(json.dumps(dict(
        created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        run=run_name, clearances=[float(c) for c in clearances], reference=float(reference),
        common_subset_size=len(common),
        scenario_folders={int(c): f.name for c, f in folders.items()},
        code={"static_vs_dynamic.py": _sha256(Path(__file__)), "git_commit": _git_commit()},
    ), indent=1), encoding="utf-8")

    print(f"\ncommon subset: {len(common)} settlements with a plan at every clearance")
    for s in summary:
        print(s)
    print(f"written to {base.relative_to(DATA_DIR)}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", default=DEFAULT_RUN)
    ap.add_argument("--clearance", type=float, default=DEFAULT_CLEARANCE_M,
                    help="destination clearance from the exposure zone, metres")
    ap.add_argument("--step", choices=("reconstruct", "static", "checks", "indicators", "double",
                                       "sensitivity"),
                    default="double", help="default: the whole analysis twice, compared")
    ap.add_argument("--clearances", type=float, nargs="+", default=[0, 250, 500, 1000],
                    help="clearances for --step sensitivity, metres")
    ap.add_argument("--folder", help="step-1 output folder name (default: the latest for run and clearance)")
    args = ap.parse_args(argv)

    if args.step == "double":
        return run_double(args.run, args.clearance)
    if args.step == "sensitivity":
        return run_sensitivity(args.run, args.clearances)
    if args.step != "reconstruct":
        folder = EXPORTS_DIR / args.folder if args.folder else _latest_folder(args.run, args.clearance)
        return {"static": run_static, "checks": run_checks, "indicators": run_indicators}[args.step](folder)

    hours, agreement = reconstruct(args.run, args.clearance)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out = EXPORTS_DIR / f"{args.run}_{int(args.clearance)}m_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    (out / "reconstruction.json").write_text(json.dumps(hours, indent=1, default=str), encoding="utf-8")
    (out / "agreement.json").write_text(json.dumps(agreement, indent=1, default=str), encoding="utf-8")
    (out / "provenance.json").write_text(json.dumps(provenance(args.run, args.clearance), indent=1),
                                         encoding="utf-8")
    print(f"\nall agree: {agreement['all_agree']}  removed edges cumulative: "
          f"{agreement['removed_cumulative']}  hours with parallel-key conflicts: "
          f"{agreement['hours_with_parallel_key_conflicts']}")
    print(f"written to {out.relative_to(DATA_DIR)}")
    return 0 if agreement["all_agree"] else 1


if __name__ == "__main__":
    sys.exit(main())
