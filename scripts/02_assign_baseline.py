"""
Stage 4 -- Guelat baseline assignment.

Produces the baseline commodity flows v_a^p that the disruption analysis is
measured against.  This, not scripts/legacy/02_baseline.py, is the assignment
result: 02 was an all-or-nothing feasibility check that showed the network
was routable, and its travel-time-only cost made rail look slower than
truck and therefore barely used.

Inputs   data_processed/{nodes,edges,transfers}.csv
         data_processed/od_commodities.csv

Outputs  outputs/baseline/
             baseline_arc_flows.csv          v_a^p and v_a on every arc
             baseline_edge_commodity.csv     flows folded back onto edges
             baseline_od_skim.csv            per-OD cost, time, itinerary
             baseline_summary.txt
             baseline_convergence.csv
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import config as C
from lib import preflight
from lib import demand as D
from lib import guelat as G
from lib import network as N
from lib import skim as S


def save_arc_flows(net, result, out_dir):
    total = result.arc_flow_total
    frame = pd.DataFrame(
        {
            "arc_id": np.arange(net.n_arcs),
            "edge_id": net.arc_edge_id,
            "from_node": net.node_ids[net.arc_u],
            "to_node": net.node_ids[net.arc_v],
            "mode": np.where(
                net.arc_is_transfer,
                "transfer",
                np.array(N.MODES + ("",))[np.clip(net.arc_mode, 0, 3)],
            ),
            "is_transfer": net.arc_is_transfer,
            "terminal_id": net.arc_terminal,
            "length_km": net.arc_length_km,
            "capacity_tons_day": net.arc_capacity,
            "tons_daily_total": total,
        }
    )
    for p, f in sorted(result.arc_flow_by_product.items()):
        frame[f"tons_daily_{p}"] = f

    frame["volume_capacity_ratio"] = G.congestion_ratio(net, total)
    frame["travel_time_hr"] = G.arc_time(net, total)

    used = frame[frame["tons_daily_total"] > 1e-9].copy()
    used.to_csv(out_dir / "baseline_arc_flows.csv", index=False)
    return frame, used


def main():
    preflight.require(
        C.NODES_FILE,
        C.EDGES_FILE,
        C.TRANSFERS_FILE,
        C.OD_FILE,
    )
    start = time.time()
    C.BASELINE_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("STAGE 4  --  GUELAT MULTIMODE MULTIPRODUCT BASELINE ASSIGNMENT")
    print("=" * 70)

    print("\nNetwork")
    net = N.load_network()

    print("\nDemand")
    od = D.build_od_pairs()
    demands = D.build_demands(net, od)
    total_demand = sum(d.total_tons for d in demands)
    print(f"  OD node pairs         {len(od):,}")
    print(f"  total demand          {total_demand:,.0f} tons/day")
    print("  value of time ($/ton-hour), from FAF value per ton:")
    for d in demands:
        print(
            f"    {d.product}  {C.COMMODITY_LABELS[d.product][:34]:<34}"
            f"  {d.vot:.5f}   {d.total_tons:>9,.0f} t/d"
        )

    print("\nAssignment")
    print(
        f"  road ${C.MONEY_COST_PER_TON_KM['road']:.4f}/ton-km   "
        f"rail ${C.MONEY_COST_PER_TON_KM['rail']:.4f}/ton-km   "
        f"transfer ${C.TRANSFER_COST_PER_TON:.2f}/ton"
    )
    print(
        f"  BPR alpha={C.BPR_ALPHA}, beta={C.BPR_BETA}, "
        f"background utilisation {C.BACKGROUND_UTILISATION:.0%}"
    )
    print()

    result = G.assign(
        net,
        demands,
        active=None,
        allow_truck_only=False,      # FAF recorded these tons as rail
        max_iterations=C.GUELAT_MAX_ITERATIONS,
        label="baseline",
    )

    print("\nPer-OD skim at equilibrium costs")
    od_skim = S.skim(
        net, demands, result.arc_flow_total, allow_truck_only=False
    )
    od_skim = od_skim.merge(
        od[["od_id", "origin_node", "destination_node", "value_per_ton"]],
        on="od_id",
        how="left",
    )
    od_skim.to_csv(C.BASELINE_DIR / "baseline_od_skim.csv", index=False)

    frame, used = save_arc_flows(net, result, C.BASELINE_DIR)

    # ---- flows folded back onto the undirected source edges ---------
    phys = frame[~frame["is_transfer"]].copy()
    phys["physical_edge_id"] = (
        phys["edge_id"].str.replace("::rev", "", regex=False)
    )
    cols = ["tons_daily_total"] + [
        c for c in phys.columns if c.startswith("tons_daily_sctg")
    ]
    edge_tot = (
        phys.groupby(["physical_edge_id", "mode"], as_index=False)[cols].sum()
    )
    edge_tot = edge_tot[edge_tot["tons_daily_total"] > 1e-9]
    edge_tot.to_csv(C.BASELINE_DIR / "baseline_edge_commodity.csv", index=False)

    pd.DataFrame(
        {
            "iteration": np.arange(1, len(result.gap_history) + 1),
            "relative_gap": result.gap_history,
        }
    ).to_csv(C.BASELINE_DIR / "baseline_convergence.csv", index=False)

    #summary
    served = od_skim[od_skim["itinerary"] != "unserved"]
    unserved = od_skim[od_skim["itinerary"] == "unserved"]
    tons_served = served["tons_daily"].sum()

    w = served["tons_daily"]
    ton_km_rail = float((served["rail_km"] * w).sum())
    ton_km_road = float((served["road_km"] * w).sum())
    rail_share = ton_km_rail / max(ton_km_rail + ton_km_road, 1e-9)

    lines = [
        "GUELAT BASELINE ASSIGNMENT  (Stage 4)",
        "=" * 60,
        "",
        f"Algorithm            Gauss-Seidel-Linear Approximation",
        f"Products             {len(demands)}",
        f"Iterations           {result.iterations}",
        f"Relative gap         {result.relative_gap:.3e}"
        f"  (tolerance {C.GUELAT_RELATIVE_GAP_TOL:.0e})",
        f"Objective F(v)       ${result.objective:,.0f} per day",
        "",
        f"Demand               {total_demand:,.1f} tons/day",
        f"Assigned             {tons_served:,.1f} tons/day"
        f"  ({100 * tons_served / total_demand:.2f}%)",
        f"No feasible rail itinerary  {unserved['tons_daily'].sum():,.1f}"
        f" tons/day ({len(unserved):,} OD records)",
        "",
        "MODAL SPLIT OF THE ASSIGNED FREIGHT (ton-kilometres)",
        f"  rail   {ton_km_rail:>18,.0f}   {rail_share:6.1%}",
        f"  road   {ton_km_road:>18,.0f}   {1 - rail_share:6.1%}",
        "",
        "  The feasibility run in scripts/legacy/02_baseline.py gave a",
        "  ton-weighted rail distance share of 0.010 because its cost",
        "  was travel time alone and rail was assumed slower than road.",
        "  With Guelat costs, rail line-haul is 3.4x cheaper per ton-km",
        "  than truck and the modal split becomes realistic.",
        "",
        "AVERAGE ITINERARY, TON WEIGHTED",
        f"  generalized cost   ${float((served['generalized_cost_usd_per_ton'] * w).sum() / w.sum()):,.2f} per ton",
        f"  transport time     {float((served['travel_time_hr'] * w).sum() / w.sum()):,.1f} hours",
        f"  rail distance      {float((served['rail_km'] * w).sum() / w.sum()):,.0f} km",
        f"  road distance      {float((served['road_km'] * w).sum() / w.sum()):,.0f} km",
        f"  transfers          {float((served['transfer_count'] * w).sum() / w.sum()):,.2f}",
        "",
        "BY COMMODITY GROUP",
    ]

    by_p = served.groupby("commodity_group").apply(
        lambda g: pd.Series(
            {
                "tons_daily": g["tons_daily"].sum(),
                "cost_per_ton": np.average(
                    g["generalized_cost_usd_per_ton"], weights=g["tons_daily"]
                ),
                "hours": np.average(
                    g["travel_time_hr"], weights=g["tons_daily"]
                ),
                "rail_km": np.average(g["rail_km"], weights=g["tons_daily"]),
                "road_km": np.average(g["road_km"], weights=g["tons_daily"]),
            }
        ),
        include_groups=False,
    )
    for p, r in by_p.iterrows():
        lines.append(
            f"  {p}  {C.COMMODITY_LABELS[p][:30]:<30}"
            f"{r.tons_daily:>9,.0f} t/d  ${r.cost_per_ton:>7,.2f}/ton"
            f"  {r.hours:>6,.0f} h  rail {r.rail_km:>5,.0f} km"
            f"  road {r.road_km:>5,.0f} km"
        )

    lines += [
        "",
        "CONGESTION",
        f"  arcs carrying flow        {len(used):,}",
        f"  arcs above 90% of capacity {int((frame['volume_capacity_ratio'] > 0.9).sum()):,}",
        f"  max volume/capacity        {frame['volume_capacity_ratio'].max():.3f}",
        "",
        f"Runtime {time.time() - start:,.0f} s",
    ]

    text = "\n".join(lines)
    (C.REPORTS / "baseline_summary.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"\nWritten to {C.BASELINE_DIR}")


if __name__ == "__main__":
    main()
