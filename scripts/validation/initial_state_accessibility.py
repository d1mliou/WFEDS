"""How far modelled accessibility depends on the initial fire state (article).

Compares the stored accessibility outputs of the reference run, which starts
from the whole observed initial fire front, with run A, which starts from a
single ignition point and is otherwise identical. Runs B and C enter a compact
summary table only. The method and the agreed decisions are in the vault note
"Methods/Initial fire state and accessibility".

Stored outputs only: no new fire simulation and no new routing. The settlement
states come from each run's `timestep_evacuation.gpkg` (layer `at_risk`) and the
hourly counts are checked against its `timestep_summary.json` before anything
is computed.

Time differences are run A minus reference: positive means the settlement
becomes at risk, or loses its route, later in run A.

Outputs (git-ignored, under DATA_DIR):
    Exports/initial_state_accessibility/<timestamp>/
        settlements.csv         per settlement and run: first at-risk,
                                first cut_off and first impacted hour
        comparison.csv          reference against run A per settlement:
                                group (both / reference only / A only)
                                and the A minus reference differences
        hourly.csv              per run and hour: at risk, routed,
                                cut_off, impacted, known population
        runs_summary.csv        compact table of all runs, with the
                                routed -> cut_off transitions kept apart
                                from the settlements never routed
        accessibility_by_hour.png
        checks.json, provenance.json, double_run.json

Run (from the repository root):
    python scripts/validation/initial_state_accessibility.py
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cell2fire"))

from _paths import DATA_DIR                                            # noqa: E402
from static_vs_dynamic import (_git_commit, _sha256, settlement_id,    # noqa: E402
                               write_csv)

RUNS_DIR = DATA_DIR / "Fire" / "cell2fire" / "runs"
EXPORTS_DIR = DATA_DIR / "Exports" / "initial_state_accessibility"
REFERENCE = "north_evia_2021_validation"
POINT = "cmp_a_point_era5"
RUNS = {REFERENCE: "initial front", POINT: "single ignition point",
        "cmp_b_point_viirsdir": "point, fixed VIIRS direction (B)",
        "cmp_c_fpl60": "initial front, coarser fire period (C)"}
STATES = ("ok", "cut_off", "impacted")


# --- Pure helpers (no data access; covered by tests) -------------------------
def settlement_timeline(records):
    """records: iterable of dicts with settlement_id, period, status, population.
    Returns {settlement_id: dict(first_at_risk, first_cut_off, first_impacted,
    population)}; a settlement appears only if it is ever at risk."""
    out = {}
    for r in sorted(records, key=lambda r: (r["settlement_id"], r["period"])):
        s = out.setdefault(r["settlement_id"], dict(first_at_risk=r["period"], first_cut_off=None,
                                                    first_impacted=None, population=r["population"]))
        if r["status"] == "cut_off" and s["first_cut_off"] is None:
            s["first_cut_off"] = r["period"]
        if r["status"] == "impacted" and s["first_impacted"] is None:
            s["first_impacted"] = r["period"]
    return out


def hourly_counts(records, hours):
    """Per hour: at risk, routed, cut_off, impacted, known population of the
    settlements at risk and the number with unknown population."""
    out = []
    for t in hours:
        rows = [r for r in records if r["period"] == t]
        known = [r["population"] for r in rows if r["population"] is not None]
        out.append(dict(hour=t, at_risk=len(rows),
                        routed=sum(r["status"] == "ok" for r in rows),
                        cut_off=sum(r["status"] == "cut_off" for r in rows),
                        impacted=sum(r["status"] == "impacted" for r in rows),
                        population_known=sum(known), population_unknown=len(rows) - len(known)))
    return out


def route_losses(records):
    """How settlements end up without a route (supervisor, 2026-12-03), so that
    a loss of access is not confused with a settlement that never had a route.
    Over consecutive stored hours of each settlement:
      never_routed                  ever at risk, never routed
      transitions_routed_to_cut_off routed in one hour, cut_off in the next
      settlements_losing_route      settlements with such a transition
      routed_to_impacted            routed in one hour, impacted in the next
      cut_off_to_routed             recoveries, recorded and expected to be 0"""
    seq = {}
    for r in sorted(records, key=lambda r: (r["settlement_id"], r["period"])):
        seq.setdefault(r["settlement_id"], []).append(r["status"])
    pairs = [(sid, a, b) for sid, st in seq.items() for a, b in zip(st, st[1:])]
    to_cut = [sid for sid, a, b in pairs if a == "ok" and b == "cut_off"]
    return dict(
        never_routed=sum("ok" not in st for st in seq.values()),
        transitions_routed_to_cut_off=len(to_cut),
        settlements_losing_route=len(set(to_cut)),
        routed_to_impacted=sum(a == "ok" and b == "impacted" for _, a, b in pairs),
        cut_off_to_routed=sum(a == "cut_off" and b == "ok" for _, a, b in pairs),
    )


def _diff(a, b):
    return (a - b) if (a is not None and b is not None) else None


def compare_settlements(ref, other):
    """Settlement by settlement, reference against another run. Group: both,
    reference_only, other_only (ever at risk). Differences are other minus
    reference, only where both hours exist."""
    rows = []
    for sid in sorted(set(ref) | set(other)):
        r, o = ref.get(sid), other.get(sid)
        group = "both" if (r and o) else ("reference_only" if r else "other_only")
        rows.append(dict(
            settlement_id=sid, group=group,
            population=(r or o)["population"],
            ref_first_at_risk=r and r["first_at_risk"], other_first_at_risk=o and o["first_at_risk"],
            diff_at_risk_h=_diff(o and o["first_at_risk"], r and r["first_at_risk"]),
            ref_first_cut_off=r and r["first_cut_off"], other_first_cut_off=o and o["first_cut_off"],
            diff_cut_off_h=_diff(o and o["first_cut_off"], r and r["first_cut_off"]),
            ref_impacted=bool(r and r["first_impacted"] is not None),
            other_impacted=bool(o and o["first_impacted"] is not None),
        ))
    return rows


# --- Data-backed -------------------------------------------------------------
def load_run(run):
    """Stored per-settlement states of one run, checked against its summary."""
    import geopandas as gpd

    d = RUNS_DIR / run
    gdf = gpd.read_file(d / "timestep_evacuation.gpkg", layer="at_risk")
    summary = json.loads((d / "timestep_summary.json").read_text(encoding="utf-8"))
    records = []
    for _, r in gdf.iterrows():
        pop = r["census2021"]
        records.append(dict(settlement_id=settlement_id(r["NAME_OIK"], r.geometry.x, r.geometry.y),
                            period=int(r["period"]), status=str(r["status"]),
                            population=None if pop is None or (isinstance(pop, float) and math.isnan(pop))
                            else int(pop)))
    hours = [s["period"] for s in summary]
    counts = hourly_counts(records, hours)
    mismatch = [dict(hour=c["hour"], computed=(c["at_risk"], c["routed"], c["cut_off"], c["impacted"]),
                     stored=(s["at_risk"], s["routed"], s["cut_off"], s["impacted"]))
                for c, s in zip(counts, summary)
                if (c["at_risk"], c["routed"], c["cut_off"], c["impacted"])
                != (s["at_risk"], s["routed"], s["cut_off"], s["impacted"])]
    unknown = sorted({r["status"] for r in records} - set(STATES))
    metrics = json.loads((d / "validation_metrics.json").read_text(encoding="utf-8"))["naive"]
    return dict(records=records, hours=hours, summary=summary, counts=counts,
                check=dict(run=run, counts_match_summary=not mismatch, mismatches=mismatch,
                           unknown_states=unknown),
                fire=dict(area_24h_km2=summary[-1]["fire_km2"], iou_pct=metrics["iou_pct"],
                          precision_pct=metrics["precision_pct"], recall_pct=metrics["recall_pct"]))


def analyse(folder):
    data = {run: load_run(run) for run in RUNS}
    checks = {run: d["check"] for run, d in data.items()}
    ok = all(c["counts_match_summary"] and not c["unknown_states"] for c in checks.values())
    (folder / "checks.json").write_text(json.dumps(dict(all_ok=ok, runs=checks), indent=1),
                                        encoding="utf-8")
    if not ok:
        raise SystemExit(f"stored states disagree with the run summaries, see {folder / 'checks.json'}")

    timelines = {run: settlement_timeline(d["records"]) for run, d in data.items()}

    sett_rows = []
    for run, tl in timelines.items():
        for sid, s in sorted(tl.items()):
            sett_rows.append(dict(run=run, settlement_id=sid, **s))
    write_csv(folder / "settlements.csv", sett_rows,
              ["run", "settlement_id", "first_at_risk", "first_cut_off", "first_impacted", "population"])

    comp = compare_settlements(timelines[REFERENCE], timelines[POINT])
    write_csv(folder / "comparison.csv", comp, list(comp[0]))

    hourly = []
    for run, d in data.items():
        for c in d["counts"]:
            hourly.append(dict(run=run, **c))
    write_csv(folder / "hourly.csv", hourly, list(hourly[0]))

    summary = []
    for run, d in data.items():
        tl, last = timelines[run], d["counts"][-1]
        iou = d["fire"]["iou_pct"] / 100
        summary.append(dict(
            run=run, label=RUNS[run],
            ever_at_risk=len(tl),
            ever_cut_off=sum(s["first_cut_off"] is not None for s in tl.values()),
            ever_impacted=sum(s["first_impacted"] is not None for s in tl.values()),
            **route_losses(d["records"]),
            h24_at_risk=last["at_risk"], h24_routed=last["routed"], h24_cut_off=last["cut_off"],
            h24_impacted=last["impacted"],
            population_ever_at_risk_known=sum(s["population"] for s in tl.values() if s["population"] is not None),
            population_ever_at_risk_unknown=sum(s["population"] is None for s in tl.values()),
            fire_area_24h_km2=d["fire"]["area_24h_km2"],
            fire_f1_from_iou=round(2 * iou / (1 + iou), 2),
            fire_precision_pct=d["fire"]["precision_pct"], fire_recall_pct=d["fire"]["recall_pct"],
        ))
    write_csv(folder / "runs_summary.csv", summary, list(summary[0]))
    plot(folder, data)
    return comp, summary


def plot(folder, data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, ax = plt.subplots(figsize=(7, 3.6))
    for run, color in ((REFERENCE, "#b2182b"), (POINT, "#2166ac")):
        c = data[run]["counts"]
        h = [x["hour"] for x in c]
        ax.step(h, [x["at_risk"] for x in c], where="mid", color=color, label=f"At risk, {RUNS[run]}")
        ax.step(h, [x["cut_off"] for x in c], where="mid", color=color, linestyle="--",
                label=f"Cut off, {RUNS[run]}")
    ax.set_xlabel("Simulation hour")
    ax.set_ylabel("Settlements")
    ax.set_xticks(range(0, 25, 3))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", color="0.9")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(folder / "accessibility_by_hour.png", dpi=300)
    plt.close(fig)


RESULT_FILES = ("checks.json", "settlements.csv", "comparison.csv", "hourly.csv", "runs_summary.csv")


def run_once(base):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    folder = base / stamp
    folder.mkdir(parents=True, exist_ok=False)
    analyse(folder)
    inputs = {f"{run}/{name}": _sha256(RUNS_DIR / run / name) for run in RUNS
              for name in ("timestep_evacuation.gpkg", "timestep_summary.json", "validation_metrics.json")}
    (folder / "provenance.json").write_text(json.dumps(dict(
        created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        runs=RUNS, reference=REFERENCE, point=POINT, inputs=inputs,
        code={"initial_state_accessibility.py": _sha256(Path(__file__)), "git_commit": _git_commit()},
    ), indent=1), encoding="utf-8")
    return folder


def main():
    a, b = run_once(EXPORTS_DIR), run_once(EXPORTS_DIR)
    files = {n: _sha256(a / n) == _sha256(b / n) for n in RESULT_FILES}
    report = dict(run_a=a.name, run_b=b.name, identical=all(files.values()), files=files)
    for f in (a, b):
        (f / "double_run.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"double run identical: {report['identical']}   folders: {a.relative_to(DATA_DIR)} and {b.name}")
    return 0 if report["identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
