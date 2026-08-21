"""
Stage 6 -- disrupted reassignment and economic losses.

For each day on the recovery timeline the flooded arcs and closed
terminals are removed from the network, the Guelat assignment is run
again on what is left, and the result is differenced against the baseline:

    L_p = L_linehaul + L_transfer + L_delay + L_modeshift + L_unserved

The network only changes when something reopens, so the assignment is run
once per distinct availability pattern rather than once per day, and the
daily loss rates are integrated across the intervals between them.

Under disruption an all-road itinerary is allowed for freight that FAF
recorded as rail, at a mode-shift penalty.  That is how a modal shift
shows up in the results.  scripts/07_modeshift_contrast.py runs the same
day with mode shift forbidden, which separates "freight got more
expensive" from "freight could not move at all".

Inputs   outputs/baseline/baseline_od_skim.csv
         outputs/hazard/helene_arc_recovery.csv
         outputs/hazard/helene_terminal_recovery.csv

Outputs  outputs/disruption/
             disruption_daily.csv
             disruption_totals_by_commodity.csv
             disruption_od_worst_day.csv
             disruption_arc_diversion.csv
             disruption_summary.txt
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
from lib import recovery as R
from lib import losses as L
from lib import skim as S


def main(report_only=False):
    preflight.require(
        C.OD_FILE,
        C.BASELINE_DIR / "baseline_od_skim.csv",
        C.BASELINE_DIR / "baseline_arc_flows.csv",
        C.HAZARD_OUT / "helene_arc_recovery.csv",
    )
    """
    report_only re-derives every table that follows from
    disruption_daily.csv without re-solving the network.  Use it after
    changing the analysis horizon or the way losses are integrated.
    """
    start = time.time()
    C.DISRUPTION_OUT.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"STAGE 6  --  DISRUPTED REASSIGNMENT AND ECONOMIC LOSSES")
    print(f"             {C.SCENARIO_LABEL}")
    print("=" * 70)

    net = N.load_network()
    od = D.build_od_pairs()
    demands = D.build_demands(net, od)
    od_meta = od[["od_id", "origin_node", "destination_node", "value_per_ton"]]

    baseline_skim = pd.read_csv(
        C.BASELINE_DIR / "baseline_od_skim.csv"
    )
    baseline_flows = {}
    arcs = pd.read_csv(C.BASELINE_DIR / "baseline_arc_flows.csv")
    for p in C.COMMODITY_LABELS:
        col = f"tons_daily_{p}"
        f = np.zeros(net.n_arcs)
        if col in arcs.columns:
            f[arcs["arc_id"].to_numpy()] = arcs[col].to_numpy()
        baseline_flows[p] = f
    baseline_total = sum(baseline_flows.values())

    arc_rec = pd.read_csv(C.HAZARD_OUT / "helene_arc_recovery.csv")
    term_file = C.HAZARD_OUT / "helene_terminal_recovery.csv"
    try:
        term_rec = pd.read_csv(term_file)
    except Exception:
        term_rec = pd.DataFrame()
    if "recovery_days" not in term_rec.columns:
        term_rec = pd.DataFrame(columns=["transfer_id", "recovery_days"])

    base_ids = L.base_edge_ids(net)

    print(f"\nDamaged arcs      {len(arc_rec):,}")
    print(f"Closed transfers  {len(term_rec):,}")
    print(
        f"Longest recovery  {arc_rec['arc_recovery_days'].max():,.1f} days"
    )

    # ---- which days actually give a different network ---------------
    # Solving a day is ~20 minutes, so only days that give a genuinely
    # different network are solved; integrate() then holds each solved
    # rate until the next one.  The key is the closed SET, not its size:
    # two days can close the same NUMBER of arcs while closing different
    # arcs, and keying on the count would silently skip the second.
    days = []
    seen = set()
    for day in C.ANALYSIS_DAYS:
        closed_arcs = frozenset(
            arc_rec.loc[arc_rec["arc_recovery_days"] > day, "edge_id"]
        )
        closed_terms = frozenset(
            term_rec.loc[term_rec["recovery_days"] > day, "transfer_id"]
            if len(term_rec) else []
        )
        state = (closed_arcs, closed_terms)
        if state not in seen:
            seen.add(state)
            days.append((day, len(closed_arcs) + len(closed_terms)))
    print("\nDistinct network states on the recovery timeline:")
    for day, n_closed in days:
        print(f"  day {day:>3}   {n_closed:>6,} arcs out of service")

    # ---- solve each state -------------------------------------------
    daily_rows = []
    od_worst = None
    arc_worst = None
    worst_loss = -np.inf
    worst_day_label = None
    warm = baseline_flows

    for day, n_closed in (() if report_only else days):
        print(f"\n{'-' * 66}\nDAY {day}   ({n_closed:,} arcs closed)")
        if n_closed == 0:
            print("  network intact, skipping")
            continue

        active, arc_closed = L.closure_mask(
            net, base_ids, arc_rec, term_rec, day
        )
        res = G.assign(
            net, demands,
            active=active,
            allow_truck_only=True,
            warm_start=None,   # the intact-network flows are infeasible here
            max_iterations=C.GUELAT_MAX_ITERATIONS,
            gap_tol=C.GUELAT_RELATIVE_GAP_TOL_DISRUPTED,
            label=f"day{day}",
        )
        warm = res.arc_flow_by_product

        sk = S.skim(
            net, demands, res.arc_flow_total,
            active=active, allow_truck_only=True, verbose=False,
        )
        cmp = L.compare(baseline_skim, sk, od_meta)
        cmp["day"] = day

        agg = cmp.groupby("commodity_group_b").agg(
            tons_daily=("tons_daily", "sum"),
            L_linehaul=("L_linehaul", "sum"),
            L_transfer=("L_transfer", "sum"),
            L_delay=("L_delay", "sum"),
            L_modeshift=("L_modeshift", "sum"),
            L_transport=("L_transport", "sum"),
            unserved_tons=("unserved_tons", "sum"),
            unserved_value_usd=("unserved_value_usd", "sum"),
            unserved_delay_floor_usd=("unserved_delay_floor_usd", "sum"),
            mode_shifted_tons=(
                "tons_daily",
                lambda s: float(
                    s[cmp.loc[s.index, "mode_shifted"]].sum()
                ),
            ),
        ).reset_index().rename(columns={"commodity_group_b": "commodity_group"})
        agg["day"] = day
        agg["arcs_closed"] = n_closed
        daily_rows.append(agg)

        print(
            f"  transport loss ${agg['L_transport'].sum():,.0f}/day   "
            f"unserved {agg['unserved_tons'].sum():,.0f} t/d   "
            f"shifted to truck {agg['mode_shifted_tons'].sum():,.0f} t/d"
        )

        # keep the detail for whichever day actually costs the most
        day_loss = float(agg["L_transport"].sum())
        if od_worst is None or day_loss > worst_loss:
            worst_loss = day_loss
            od_worst = cmp
            arc_worst = res.arc_flow_total.copy()
            worst_day_label = day

    if report_only:
        daily = pd.read_csv(C.DISRUPTION_OUT / "disruption_daily.csv")
        print(
            f"\nre-deriving totals from {len(daily):,} saved daily rows, "
            f"horizon {C.ANALYSIS_HORIZON_DAYS} days"
        )
    else:
        daily = pd.concat(daily_rows, ignore_index=True)
        daily.to_csv(C.DISRUPTION_OUT / "disruption_daily.csv", index=False)

    integ = L.integrate(daily, C.ANALYSIS_HORIZON_DAYS)
    integ.to_csv(C.DISRUPTION_OUT / "disruption_daily_integrated.csv",
                 index=False)

    totals = integ.groupby("commodity_group").agg(
        L_linehaul_usd=("L_linehaul_total", "sum"),
        L_transfer_usd=("L_transfer_total", "sum"),
        L_delay_usd=("L_delay_total", "sum"),
        L_modeshift_usd=("L_modeshift_total", "sum"),
        L_transport_usd=("L_transport_total", "sum"),
        unserved_ton_days=("unserved_tons_total", "sum"),
        unserved_value_exposed_usd=("unserved_value_usd_total", "sum"),
        unserved_delay_floor_usd=("unserved_delay_floor_usd_total", "sum"),
    ).reset_index()
    totals["commodity_name"] = totals["commodity_group"].map(
        C.COMMODITY_LABELS
    )
    totals.to_csv(
        C.DISRUPTION_OUT / "disruption_totals_by_commodity.csv", index=False
    )

    # ---- worst-day detail --------------------------------------------
    keep = [
        "od_id", "commodity_group_b", "direction_b", "tons_daily",
        "itinerary_b", "itinerary_d", "mode_shifted", "served_disrupted",
        "generalized_cost_usd_per_ton_b", "generalized_cost_usd_per_ton_d",
        "travel_time_hr_b", "travel_time_hr_d",
        "rail_km_b", "rail_km_d", "road_km_b", "road_km_d",
        "transfer_count_b", "transfer_count_d",
        "L_linehaul", "L_transfer", "L_delay", "L_modeshift", "L_transport",
        "unserved_tons", "day",
    ]
    if od_worst is not None:
        od_worst[[c for c in keep if c in od_worst.columns]].to_csv(
            C.DISRUPTION_OUT / "disruption_od_worst_day.csv", index=False
        )

    # ---- where the freight went --------------------------------------
    if arc_worst is None:
        arc_worst = baseline_total
    div = pd.DataFrame(
        {
            "arc_id": np.arange(net.n_arcs),
            "edge_id": net.arc_edge_id,
            "mode": np.where(
                net.arc_is_transfer, "transfer",
                np.array(N.MODES + ("",))[np.clip(net.arc_mode, 0, 3)],
            ),
            "length_km": net.arc_length_km,
            "baseline_tons_daily": baseline_total,
            "disrupted_tons_daily": arc_worst,
        }
    )
    div["delta_tons_daily"] = (
        div["disrupted_tons_daily"] - div["baseline_tons_daily"]
    )
    div = div[div[["baseline_tons_daily", "disrupted_tons_daily"]].max(axis=1)
              > 1e-6]
    div.sort_values("delta_tons_daily", ascending=False).to_csv(
        C.DISRUPTION_OUT / "disruption_arc_diversion.csv", index=False
    )

    # ---- summary ------------------------------------------------------
    worst = daily.groupby("day")["L_transport"].sum().idxmax()
    wrow = daily[daily["day"] == worst]
    grand = totals[
        ["L_linehaul_usd", "L_transfer_usd", "L_delay_usd",
         "L_modeshift_usd"]
    ].sum()

    lines = [
        f"ECONOMIC LOSSES FROM FLOOD DISRUPTION  --  {C.SCENARIO_LABEL}",
        "=" * 68,
        "",
        "METHOD",
        "  Baseline commodity flows come from the Guelat multimode",
        "  multiproduct assignment on the intact network. For each day on",
        "  the recovery timeline the flooded arcs and closed terminals are",
        "  removed and the assignment is run again from a cold start, since",
        "  the intact-network flows are infeasible on a damaged network.",
        "  Losses are the difference between the two, integrated over a",
        f"  {C.ANALYSIS_HORIZON_DAYS}-day horizon.",
        "",
        "  Only OD records that had a feasible itinerary in the baseline",
        "  are counted, so network gaps are not charged to the flood.",
        "",
        "DISRUPTION",
        f"  arcs damaged                {len(arc_rec):,}",
        f"  terminals closed            {len(term_rec) // 2 if len(term_rec) else 0}",
        f"  longest arc recovery        {arc_rec['arc_recovery_days'].max():,.1f} days",
        f"  worst day for freight cost  day {worst}",
        "",
        "PEAK DAILY IMPACT (day %d)" % worst,
        f"  additional transport cost   ${wrow['L_transport'].sum():,.0f} per day",
        f"  freight shifted to truck    {wrow['mode_shifted_tons'].sum():,.0f} tons/day",
        f"  freight with no itinerary   {wrow['unserved_tons'].sum():,.0f} tons/day",
        "",
        f"TOTAL OVER {C.ANALYSIS_HORIZON_DAYS} DAYS",
        f"  line-haul cost increase     ${grand['L_linehaul_usd']:>14,.0f}",
        f"  transfer cost increase      ${grand['L_transfer_usd']:>14,.0f}",
        f"  delay cost                  ${grand['L_delay_usd']:>14,.0f}",
        f"  mode-shift penalty          ${grand['L_modeshift_usd']:>14,.0f}",
        "  " + "-" * 44,
        f"  TRANSPORT LOSS              ${grand.sum():>14,.0f}",
        "",
        "  Freight that could not move at all is reported separately",
        "  rather than folded in, because it may be delayed rather than",
        "  lost:",
        f"    unserved freight          {totals['unserved_ton_days'].sum():,.0f} ton-days",
        f"    value exposed (upper bd)  ${totals['unserved_value_exposed_usd'].sum():,.0f}",
        f"    delay-equivalent (lower)  ${totals['unserved_delay_floor_usd'].sum():,.0f}",
        "",
        "BY COMMODITY",
    ]
    for _, r in totals.sort_values(
        "L_transport_usd", ascending=False
    ).iterrows():
        lines.append(
            f"  {r.commodity_group}  {str(r.commodity_name)[:28]:<28}"
            f"  transport ${r.L_transport_usd:>12,.0f}"
            f"   unserved {r.unserved_ton_days:>9,.0f} ton-days"
        )

    lines += [
        "",
        "DAILY PROFILE",
        f"  {'day':>5} {'arcs closed':>12} {'transport $/day':>18}"
        f" {'truck shift t/d':>16} {'unserved t/d':>13}",
    ]
    for day, g in daily.groupby("day"):
        lines.append(
            f"  {day:>5} {int(g['arcs_closed'].iat[0]):>12,}"
            f" {g['L_transport'].sum():>18,.0f}"
            f" {g['mode_shifted_tons'].sum():>16,.0f}"
            f" {g['unserved_tons'].sum():>13,.0f}"
        )

    lines += ["", f"Runtime {time.time() - start:,.0f} s"]

    text = "\n".join(lines)
    (C.REPORTS / "disruption_summary.txt").write_text(
        text, encoding="utf-8"
    )
    print("\n" + text)


if __name__ == "__main__":
    main(report_only="--report-only" in sys.argv)
