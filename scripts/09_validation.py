"""
Validation.

Four things get validated separately, because a plausible final number can
come out of a model whose parts are individually wrong:

    hazard model    did it flag the places that actually flooded?
    network model   is the graph structurally what the model assumes?
    freight model   are the baseline flows consistent with FAF?
    impact model    are the loss magnitudes the right order of size?

Outputs  outputs/validation_report.txt
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import config as C

OUT = C.REPORTS / "validation_report.txt"
lines = []


def say(s=""):
    lines.append(s)
    print(s)


def head(title):
    say()
    say(title)
    say("-" * len(title))


def validate_hazard():
    head("1. HAZARD MODEL  --  did it flag where the water actually was?")

    hp_file = C.HAZARD_OUT / "helene_hazard_points.csv"
    hwm_file = C.HAZARD_DIR / "hwm_helene_va.csv"
    if not hp_file.exists():
        say("  hazard stage not run")
        return

    import geopandas as gpd

    pts = pd.read_csv(hp_file)
    dmg = pts[pts["damage_state"] != "none"]
    say(f"  hazard points sampled           {len(pts):,}")
    say(f"  in a mapped floodplain          "
        f"{int((pts['zone_class'] != 'NONE').sum()):,}")
    say(f"  assigned a damage state         {len(dmg):,}")

    if not hwm_file.exists() or dmg.empty:
        return

    # Independent check: USGS surveyed high-water marks were not used to
    # decide which assets are damaged, only to scale county intensity.
    hwm = pd.read_csv(hwm_file, low_memory=False)
    hg = gpd.GeoDataFrame(
        hwm,
        geometry=gpd.points_from_xy(hwm["longitude"], hwm["latitude"]),
        crs="EPSG:4326",
    ).to_crs(C.PROJECT_CRS)
    dg = gpd.GeoDataFrame(
        dmg, geometry=gpd.points_from_xy(dmg["x"], dmg["y"]),
        crs=C.PROJECT_CRS,
    )

    ag = gpd.GeoDataFrame(
        pts, geometry=gpd.points_from_xy(pts["x"], pts["y"]),
        crs=C.PROJECT_CRS,
    )

    # A raw "distance to the nearest damaged asset" mostly measures how
    # sparse the freight network is around each mark, not whether the
    # model got the damage right.  The meaningful test is conditional:
    # where the USGS recorded flooding AND freight infrastructure exists
    # nearby, did the model mark that infrastructure as damaged?
    d_any = gpd.sjoin_nearest(
        hg[["geometry"]], ag[["geometry"]], distance_col="d"
    ).groupby(level=0)["d"].min()
    d_dmg = gpd.sjoin_nearest(
        hg[["geometry"]], dg[["geometry"]], distance_col="d"
    ).groupby(level=0)["d"].min()

    say()
    say("  Conditional test -- of the high-water marks that have a freight")
    say("  asset nearby at all, how many sit near one the model damaged:")
    say(f"  {'radius':>8}{'marks with an asset':>22}{'of those, damaged':>20}")
    for km in (1, 2, 5):
        r = km * 1000
        has = d_any <= r
        if has.sum() == 0:
            say(f"  {km:>6} km{0:>22}{'-':>20}")
            continue
        hit = float((d_dmg.reindex(d_any.index).fillna(np.inf)[has] <= r).mean())
        say(f"  {km:>6} km{int(has.sum()):>22}{hit:>19.1%}")

    say()
    say("  The counts are small -- the USGS surveyed 5 counties in far")
    say("  southwest Virginia, and only a handful of those marks are near")
    say("  a designated freight facility -- so this is a consistency check,")
    say("  not a statistically powered validation.")
    say()
    say(f"  unconditional median distance from a mark to the nearest")
    say(f"  damaged asset            {d_dmg.median() / 1000:,.1f} km")
    say(f"  unconditional median distance to ANY freight asset")
    say(f"                           {d_any.median() / 1000:,.1f} km")
    say("  The second number is the floor: the USGS surveys stream and")
    say("  town locations, most of which have no rail or designated")
    say("  highway within kilometres, so the first can never beat it.")
    say()
    say("  The high-water marks are an independent check on location. They")
    say("  set the county intensity multiplier but never decide which")
    say("  individual assets are damaged; that is done by the FEMA")
    say("  floodplain each asset sits in.")


def validate_network():
    head("2. NETWORK MODEL  --  is the graph what the model assumes?")

    from lib import network as N

    net = N.load_network(verbose=False)
    say(f"  nodes                           {net.n_nodes:,}")
    say(f"  directed arcs                   {net.n_arcs:,}")
    say(f"  transfer arcs                   "
        f"{int(net.arc_is_transfer.sum()):,}")
    say(f"  routing states (nodes x phases) {net.n_states:,}")

    tr = pd.read_csv(C.TRANSFERS_FILE, low_memory=False)
    say(f"  BTS intermodal terminals        {tr['terminal_id'].nunique():,}")
    say()
    say("  Every road-rail transfer in the graph comes from the BTS")
    say("  TOFC/COFC facility list, so freight cannot change mode at an")
    say("  arbitrary point where a road happens to pass near a track.")

    sk = C.BASELINE_DIR / "baseline_od_skim.csv"
    if sk.exists():
        d = pd.read_csv(sk)
        served = d[d["itinerary"] != "unserved"]
        n_bad = int((served["transfer_count"] != 2).sum())
        say()
        say(f"  itineraries with exactly 2 transfers "
            f"{len(served) - n_bad:,} of {len(served):,}")
        say(f"  itineraries violating road-rail-road   {n_bad:,}")
        if n_bad == 0:
            say("  every assigned shipment uses exactly one loading and one")
            say("  unloading, which is the structure the model enforces.")


def validate_freight():
    head("3. FREIGHT MODEL  --  are the baseline flows consistent with FAF?")

    sk = C.BASELINE_DIR / "baseline_od_skim.csv"
    if not sk.exists():
        say("  baseline not run")
        return

    d = pd.read_csv(sk)
    served = d[d["itinerary"] != "unserved"]
    w = served["tons_daily"]

    demand = float(d["tons_daily"].sum())
    assigned = float(w.sum())
    say(f"  FAF rail demand in scope        {demand:,.0f} tons/day")
    say(f"  assigned to an itinerary        {assigned:,.0f} tons/day"
        f"  ({assigned / demand:.1%})")
    say(f"  no feasible rail itinerary      "
        f"{demand - assigned:,.0f} tons/day")
    say()
    say("  Conservation: the BTS county factors redistribute FAF zone")
    say("  tonnage between counties without creating any, so the demand")
    say("  total is FAF's own. Nothing is invented by the disaggregation.")

    haul = float((served["rail_km"] * w).sum() / w.sum())
    say()
    say(f"  mean rail haul, ton weighted    {haul:,.0f} km"
        f"  ({haul / 1.609:,.0f} miles)")
    say("  FAF/STB report an average Class I rail haul of roughly 900-1,000")
    say("  miles for carload freight. A Virginia-anchored subset is shorter")
    say("  than the national average, so this is the expected direction.")

    cost = float(
        (served["generalized_cost_usd_per_ton"] * w).sum() / w.sum()
    )
    money = float((served["money_usd_per_ton"] * w).sum() / w.sum())
    say()
    say(f"  mean generalized cost           ${cost:,.2f} per ton")
    say(f"    of which money                ${money:,.2f} per ton")
    say(f"    of which time                 ${cost - money:,.2f} per ton")

    road = float((served["road_km"] * w).sum() / w.sum())
    implied = (
        haul * C.MONEY_COST_PER_TON_KM["rail"]
        + road * C.MONEY_COST_PER_TON_KM["road"]
        + 2 * C.TRANSFER_COST_PER_TON
    )
    say(f"  hand check on the money term    ${implied:,.2f} per ton")
    say(f"    = {haul:,.0f} km rail x ${C.MONEY_COST_PER_TON_KM['rail']:.4f}")
    say(f"    + {road:,.0f} km road x ${C.MONEY_COST_PER_TON_KM['road']:.4f}")
    say(f"    + 2 transfers x ${C.TRANSFER_COST_PER_TON:.2f}")
    gapc = abs(implied - money) / max(money, 1e-9)
    say(f"    agreement                     {1 - gapc:.1%}")

    say()
    say("  Modal split, ton-kilometres:")
    tk_rail = float((served["rail_km"] * w).sum())
    tk_road = float((served["road_km"] * w).sum())
    say(f"    rail  {tk_rail:>18,.0f}   {tk_rail / (tk_rail + tk_road):6.1%}")
    say(f"    road  {tk_road:>18,.0f}   {tk_road / (tk_rail + tk_road):6.1%}")
    say("  These are FAF rail-mode shipments, so rail should dominate the")
    say("  line-haul and road should appear only as first and last mile.")

    conv = C.BASELINE_DIR / "baseline_convergence.csv"
    if conv.exists():
        cv = pd.read_csv(conv)
        say()
        say(f"  GSLA sweeps                     {len(cv)}")
        say(f"  final relative gap              "
            f"{cv['relative_gap'].iloc[-1]:.2e}"
            f"  (tolerance {C.GUELAT_RELATIVE_GAP_TOL:.0e})")
        g = cv["relative_gap"].to_numpy()
        ups = int((np.diff(g) > 0).sum())
        say(f"  gap fell by                     "
            f"{g[0] / g[-1]:,.0f}x over the run")
        say(f"  sweeps where the gap ticked up  {ups}")
        say("  Gauss-Seidel is not guaranteed to be monotone -- each sweep")
        say("  re-optimises one product against the others -- so a small")
        say("  upward step is expected and not a convergence failure.")


def validate_impact():
    head("4. IMPACT MODEL  --  are the loss magnitudes the right size?")

    f = C.DISRUPTION_OUT / "disruption_totals_by_commodity.csv"
    daily_f = C.DISRUPTION_OUT / "disruption_daily.csv"
    if not f.exists():
        say("  disruption stage not run")
        return

    t = pd.read_csv(f)
    daily = pd.read_csv(daily_f)
    transport = float(t["L_transport_usd"].sum())

    say(f"  additional transport cost, {C.ANALYSIS_HORIZON_DAYS} days"
        f"  ${transport:,.0f}")

    sk = pd.read_csv(C.BASELINE_DIR / "baseline_od_skim.csv")
    served = sk[sk["itinerary"] != "unserved"]
    base_daily = float(
        (served["generalized_cost_usd_per_ton"] * served["tons_daily"]).sum()
    )
    say(f"  baseline freight bill           ${base_daily:,.0f} per day")
    say(f"  loss as a share of the bill     "
        f"{transport / (base_daily * C.ANALYSIS_HORIZON_DAYS):.2%}"
        f"  over the horizon")

    foot = C.HAZARD_OUT / "helene_footprint_counties.csv"
    if foot.exists():
        fo = pd.read_csv(foot, dtype={"fips": str})
        reported = float(fo["damage_usd"].sum())
        say()
        say(f"  NOAA reported property and crop damage in the flooded")
        say(f"  Virginia counties               ${reported:,.0f}")
        say(f"  modelled freight transport loss ${transport:,.0f}"
            f"  ({transport / reported:.1%} of it)")
        say("  These measure different things: NOAA counts physical damage to")
        say("  property, the model counts the extra cost of moving freight")
        say("  around the damage. Freight rerouting being a small fraction of")
        say("  total event damage is the expected relationship.")

    say()
    say("  Peak-day check:")
    worst = daily.groupby("day")["L_transport"].sum()
    wd = worst.idxmax()
    g = daily[daily["day"] == wd]
    say(f"    worst day                     day {wd}")
    say(f"    transport loss                ${worst.max():,.0f} per day")
    say(f"    freight shifted to truck      "
        f"{g['mode_shifted_tons'].sum():,.0f} tons/day")
    say(f"    freight with no itinerary     "
        f"{g['unserved_tons'].sum():,.0f} tons/day")
    say()
    say("  Unserved freight is reported as tons and bracketed by an upper")
    say("  bound (its commodity value) and a lower bound (its delay cost),")
    say("  never as one figure, because it may be delayed rather than lost.")


def main():
    say("=" * 70)
    say("VALIDATION REPORT")
    say(f"{C.SCENARIO_LABEL}")
    say("=" * 70)

    for fn in (validate_hazard, validate_network, validate_freight,
               validate_impact):
        try:
            fn()
        except Exception as exc:                            # noqa: BLE001
            say(f"  {fn.__name__} failed: {exc}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWritten {OUT}")


if __name__ == "__main__":
    main()
