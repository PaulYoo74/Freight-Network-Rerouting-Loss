"""
Which rail structures actually set the cost of the flood, and what are
they worth?

The disruption run produced a striking result: from day 7 -- once the road
network has healed -- to day 119, the freight loss rate does not move at
all.  Restoring the damaged arcs in between changes nothing, because by
then the freight has already rerouted around the whole damaged region and
those arcs lie on no optimal path.  The cost is set entirely by the
slowest-restoring structures.

This script quantifies that.

  1. AGGREGATE VALUE.  Solve the day-7 network with the long-restoration
     arcs additionally open.  The difference in loss is what those
     structures are worth per day, and over the days they stay shut.

  2. PER-STRUCTURE SCREENING.  Open one cluster at a time and re-load the
     network.  This uses a single shortest-path loading rather than a
     converged assignment -- it is a screening rank, not a final number,
     and is labelled as such.

Outputs  outputs/disruption/criticality.csv
         outputs/disruption/criticality.txt
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from lib import config as C
from lib import preflight
from lib import demand as D
from lib import guelat as G
from lib import losses as DIS
from lib import network as N
from lib import skim as S


# Day 7: roads have healed, so what remains is purely the rail problem.
REFERENCE_DAY = 7

# "Long restoration" = still shut once the fast repairs are done.
LONG_RESTORATION_DAYS = 21

lines = []


def say(s=""):
    lines.append(s)
    print(s)


def solve_loss(net, demands, baseline_skim, od_meta, active, converged=True):
    res = G.assign(
        net, demands, active=active, allow_truck_only=True, warm_start=None,
        max_iterations=C.GUELAT_MAX_ITERATIONS if converged else 1,
        gap_tol=C.GUELAT_RELATIVE_GAP_TOL_DISRUPTED,
        verbose=False,
    )
    sk = S.skim(
        net, demands, res.arc_flow_total, active=active,
        allow_truck_only=True, verbose=False,
    )
    cmp = DIS.compare(baseline_skim, sk, od_meta)
    return (
        float(cmp["L_transport"].sum()),
        float(cmp["unserved_tons"].sum()),
        float(cmp.loc[cmp["mode_shifted"], "tons_daily"].sum()),
    )


def main():
    preflight.require(
        C.OD_FILE,
        C.BASELINE_DIR / "baseline_od_skim.csv",
        C.BASELINE_DIR / "baseline_arc_flows.csv",
        C.HAZARD_OUT / "helene_arc_recovery.csv",
        C.HAZARD_OUT / "helene_hazard_points.csv",
    )
    start = time.time()
    net = N.load_network(verbose=False)
    od = D.build_od_pairs()
    demands = D.build_demands(net, od)
    od_meta = od[["od_id", "origin_node", "destination_node", "value_per_ton"]]
    baseline_skim = pd.read_csv(C.BASELINE_DIR / "baseline_od_skim.csv")

    arc_rec = pd.read_csv(C.HAZARD_OUT / "helene_arc_recovery.csv")
    pts = pd.read_csv(C.HAZARD_OUT / "helene_hazard_points.csv")
    term = pd.DataFrame(columns=["transfer_id", "recovery_days"])
    base_ids = DIS.base_edge_ids(net)

    # where each damaged edge is
    where = pts.groupby("edge_id").agg(
        county=("county", "first"), fips=("fips", "first"),
        x=("x", "mean"), y=("y", "mean"),
    )
    arc_rec = arc_rec.join(where, on="edge_id")

    # baseline freight each damaged edge carried
    arcs = pd.read_csv(C.BASELINE_DIR / "baseline_arc_flows.csv",
                       low_memory=False)
    flow = np.zeros(net.n_arcs)
    flow[arcs["arc_id"].to_numpy()] = arcs["tons_daily_total"].to_numpy()
    eflow = pd.DataFrame({"e": base_ids, "f": flow}).groupby("e")["f"].sum()
    arc_rec["baseline_tons"] = (
        arc_rec["edge_id"].astype(str).map(eflow).fillna(0.0)
    )

    long_arcs = arc_rec[arc_rec["arc_recovery_days"] > LONG_RESTORATION_DAYS]

    say("=" * 70)
    say("CRITICAL RAIL STRUCTURES")
    say("=" * 70)
    say()
    say(f"  reference network        day {REFERENCE_DAY} "
        f"(roads healed, rail still cut)")
    say(f"  long-restoration arcs    {len(long_arcs)}"
        f"  (still shut after {LONG_RESTORATION_DAYS} days)")
    say(f"  of which rail bridges    "
        f"{int((long_arcs['asset_class'] == 'rail_bridge').sum())}")
    say(f"  longest restoration      "
        f"{long_arcs['arc_recovery_days'].max():,.0f} days")

    say()
    say("  THE STRUCTURES, by the freight they carried in the baseline")
    say(f"  {'county':<22}{'class':<18}{'damage':<11}"
        f"{'days':>6}{'arcs':>6}{'baseline t/d':>14}")
    grp = long_arcs.groupby(
        ["county", "asset_class", "worst_damage"]
    ).agg(days=("arc_recovery_days", "max"), arcs=("edge_id", "size"),
          tons=("baseline_tons", "sum")).reset_index()
    grp = grp.sort_values("tons", ascending=False)
    for _, r in grp.iterrows():
        say(f"  {str(r.county)[:21]:<22}{r.asset_class:<18}"
            f"{r.worst_damage:<11}{r.days:>6,.0f}{int(r.arcs):>6}"
            f"{r.tons:>14,.0f}")

    # ---- 1. aggregate value -----------------------------------------
    say()
    say("  1. WHAT THE LONG-RESTORATION STRUCTURES COST")

    active_ref, _ = DIS.closure_mask(net, base_ids, arc_rec, term,
                                     REFERENCE_DAY)
    loss_ref, uns_ref, shift_ref = solve_loss(
        net, demands, baseline_skim, od_meta, active_ref
    )
    say(f"     day {REFERENCE_DAY} as modelled           "
        f"${loss_ref:>12,.0f}/day   {shift_ref:>8,.0f} t/d on truck")

    # same network, but the long-restoration arcs are open
    counterfactual = arc_rec[
        arc_rec["arc_recovery_days"] <= LONG_RESTORATION_DAYS
    ]
    active_cf, _ = DIS.closure_mask(net, base_ids, counterfactual, term,
                                    REFERENCE_DAY)
    loss_cf, uns_cf, shift_cf = solve_loss(
        net, demands, baseline_skim, od_meta, active_cf
    )
    say(f"     same day, structures open  ${loss_cf:>12,.0f}/day"
        f"   {shift_cf:>8,.0f} t/d on truck")

    value_day = loss_ref - loss_cf
    days_shut = float(long_arcs["arc_recovery_days"].max()) - REFERENCE_DAY
    say()
    say(f"     VALUE OF THESE STRUCTURES  ${value_day:>12,.0f} per day")
    say(f"     days they remain shut      {days_shut:>13,.0f}")
    say(f"     TOTAL over the outage      ${value_day * days_shut:>12,.0f}")
    say()
    say(f"     They account for {value_day / max(loss_ref, 1e-9):.0%} of the "
        f"freight cost that survives the road repairs.")

    # ---- 2. per-cluster screening -----------------------------------
    say()
    say("  2. PER-STRUCTURE SCREENING")
    say("     One cluster reopened at a time, single shortest-path loading.")
    say("     A screening rank, not a converged figure.")
    say()
    say(f"     {'county':<22}{'arcs':>6}{'screening $/day saved':>24}")

    rows = []
    for county, g in long_arcs.groupby("county"):
        keep = arc_rec[~arc_rec["edge_id"].isin(set(g["edge_id"]))]
        active_c, _ = DIS.closure_mask(net, base_ids, keep, term,
                                       REFERENCE_DAY)
        loss_c, _, _ = solve_loss(
            net, demands, baseline_skim, od_meta, active_c, converged=False
        )
        rows.append({
            "county": county, "arcs": len(g),
            "baseline_tons": float(g["baseline_tons"].sum()),
            "max_recovery_days": float(g["arc_recovery_days"].max()),
            "screening_saving_usd_per_day": loss_ref - loss_c,
        })

    rank = pd.DataFrame(rows).sort_values(
        "screening_saving_usd_per_day", ascending=False
    )
    for _, r in rank.iterrows():
        say(f"     {str(r.county)[:21]:<22}{int(r.arcs):>6}"
            f"{r.screening_saving_usd_per_day:>24,.0f}")

    rank["reference_loss_usd_per_day"] = loss_ref
    rank["aggregate_value_usd_per_day"] = value_day
    rank["aggregate_value_usd_total"] = value_day * days_shut
    rank.to_csv(C.DISRUPTION_OUT / "criticality.csv", index=False)
    grp.to_csv(C.DISRUPTION_OUT / "criticality_structures.csv", index=False)

    lines.append("")
    lines.append(f"Runtime {time.time() - start:,.0f} s")
    (C.REPORTS / "criticality.txt").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(f"\nWritten {C.DISRUPTION_OUT / 'criticality.txt'}")


if __name__ == "__main__":
    main()
