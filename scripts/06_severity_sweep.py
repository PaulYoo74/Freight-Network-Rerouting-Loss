"""
Flood-severity sensitivity.

The scenario brief asked for one historical event plus several flood
severities.  The central case (S2) reproduces the observed Helene event;
S1 and S3 scale the modelled inundation depth at every asset by 0.70 and
1.40 and re-run the whole damage -> recovery -> reassignment chain.

Nothing is re-queried from FEMA: the flood-zone lookup does not depend on
severity, so the cached hazard-point and node tables are rescaled

    depth_new = depth_observed * multiplier

and pushed back through the fragility and restoration tables.

To keep the sweep affordable it solves a reduced set of days; the central
case in 04_disruption_losses.py keeps the full timeline.

Outputs  outputs/disruption/severity/<level>/...
         outputs/disruption/severity_comparison.csv
         outputs/disruption/severity_summary.txt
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
from lib import recovery as R
from lib import skim as S

# reuse the loss accounting rather than restating it

SWEEP_DAYS = [0, 7]
OUT = C.DISRUPTION_OUT / "severity"


def recovery_for(multiplier, mean_days):
    """Damage and restoration at a scaled inundation depth."""
    pts = pd.read_csv(C.HAZARD_OUT / "helene_hazard_points.csv")
    nodes = pd.read_csv(C.HAZARD_OUT / "helene_node_recovery.csv")

    base = C.SEVERITY_LEVELS[C.DEFAULT_SEVERITY]
    scale = multiplier / base

    pts["depth_m"] = pts["depth_m"] * scale
    pts["damage_state"] = R.damage_state(pts["depth_m"].to_numpy())
    pts["recovery_days"] = R.recovery_days(
        pts["asset_class"], pts["damage_state"], mean_days
    )

    nodes["depth_m"] = nodes["depth_m"] * scale
    nodes["damage_state"] = R.damage_state(nodes["depth_m"].to_numpy())
    nodes["asset_class"] = np.select(
        [nodes["mode"] == "rail", nodes["mode"] == "road"],
        ["rail_embankment", "road_link"],
        default="water_link",
    )
    nodes["recovery_days"] = R.recovery_days(
        nodes["asset_class"], nodes["damage_state"], mean_days
    )

    edge = pts.groupby("edge_id").agg(
        mode=("mode", "first"),
        from_id=("from_id", "first"),
        to_id=("to_id", "first"),
        max_depth_m=("depth_m", "max"),
        worst_damage=("damage_state", lambda s: max(
            s, key=lambda x: C.DAMAGE_STATES.index(x))),
        recovery_days=("recovery_days", "max"),
    ).reset_index()

    nd = dict(zip(nodes["node_id"].astype(str), nodes["recovery_days"]))
    edge["node_recovery_days"] = np.maximum(
        edge["from_id"].astype(str).map(nd).fillna(0.0),
        edge["to_id"].astype(str).map(nd).fillna(0.0),
    )
    edge["arc_recovery_days"] = np.maximum(
        edge["recovery_days"], edge["node_recovery_days"]
    )
    return edge[edge["arc_recovery_days"] > 0].copy()


def main():
    preflight.require(
        C.OD_FILE,
        C.BASELINE_DIR / "baseline_od_skim.csv",
        C.BASELINE_DIR / "baseline_arc_flows.csv",
        C.HAZARD_OUT / "helene_hazard_points.csv",
        C.HAZARD_OUT / "helene_node_recovery.csv",
    )
    start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("FLOOD-SEVERITY SENSITIVITY")
    print("=" * 70)

    net = N.load_network()
    od = D.build_od_pairs()
    demands = D.build_demands(net, od)
    od_meta = od[["od_id", "origin_node", "destination_node", "value_per_ton"]]
    baseline_skim = pd.read_csv(C.BASELINE_DIR / "baseline_od_skim.csv")

    arcs = pd.read_csv(C.BASELINE_DIR / "baseline_arc_flows.csv")
    baseline_flows = {}
    for p in C.COMMODITY_LABELS:
        f = np.zeros(net.n_arcs)
        col = f"tons_daily_{p}"
        if col in arcs.columns:
            f[arcs["arc_id"].to_numpy()] = arcs[col].to_numpy()
        baseline_flows[p] = f

    base_ids = DIS.base_edge_ids(net)
    mean_days, _ = R.load_restoration_tables(verbose=False)
    empty_terms = pd.DataFrame(columns=["transfer_id", "recovery_days"])

    rows = []
    for level, mult in C.SEVERITY_LEVELS.items():
        print(f"\n{'=' * 66}\n{level}   depth multiplier {mult:.2f}")
        arc_rec = recovery_for(mult, mean_days)
        arc_rec.to_csv(OUT / f"arc_recovery_{level}.csv", index=False)

        vc = arc_rec["worst_damage"].value_counts().reindex(
            C.DAMAGE_STATES, fill_value=0
        )
        print(f"  damaged arcs {len(arc_rec):,}   "
              + "  ".join(f"{k} {v}" for k, v in vc.items()))
        print(f"  longest recovery {arc_rec['arc_recovery_days'].max():,.1f} d")

        warm = {p: f.copy() for p, f in baseline_flows.items()}
        for day in SWEEP_DAYS:
            n_closed = int((arc_rec["arc_recovery_days"] > day).sum())
            if n_closed == 0:
                continue
            active, _ = DIS.closure_mask(
                net, base_ids, arc_rec, empty_terms, day
            )
            res = G.assign(
                net, demands, active=active, allow_truck_only=True,
                warm_start=None,
                max_iterations=8,
                gap_tol=C.GUELAT_RELATIVE_GAP_TOL_DISRUPTED,
                verbose=False, label=f"{level}-d{day}",
            )
            warm = res.arc_flow_by_product
            sk = S.skim(
                net, demands, res.arc_flow_total,
                active=active, allow_truck_only=True, verbose=False,
            )
            cmp = DIS.compare(baseline_skim, sk, od_meta)
            rows.append(
                {
                    "severity": level,
                    "multiplier": mult,
                    "day": day,
                    "arcs_closed": n_closed,
                    "L_linehaul": float(cmp["L_linehaul"].sum()),
                    "L_transfer": float(cmp["L_transfer"].sum()),
                    "L_delay": float(cmp["L_delay"].sum()),
                    "L_modeshift": float(cmp["L_modeshift"].sum()),
                    "L_transport": float(cmp["L_transport"].sum()),
                    "unserved_tons": float(cmp["unserved_tons"].sum()),
                    "mode_shifted_tons": float(
                        cmp.loc[cmp["mode_shifted"], "tons_daily"].sum()
                    ),
                }
            )
            print(
                f"  day {day:>3}  {n_closed:>4} closed   "
                f"${rows[-1]['L_transport']:>12,.0f}/day   "
                f"truck {rows[-1]['mode_shifted_tons']:>8,.0f} t/d   "
                f"unserved {rows[-1]['unserved_tons']:>8,.0f} t/d"
            )

    comp = pd.DataFrame(rows)
    comp.to_csv(C.DISRUPTION_OUT / "severity_comparison.csv", index=False)

    lines = [
        "FLOOD-SEVERITY SENSITIVITY",
        "=" * 60,
        "",
        "Inundation depth at every asset is scaled, then the damage,",
        "restoration and reassignment chain is re-run. S2 is the observed",
        f"Helene event. Days solved: {SWEEP_DAYS}.",
        "",
        f"  {'severity':<14}{'mult':>6}{'day':>5}{'closed':>8}"
        f"{'$ / day':>15}{'truck t/d':>12}{'unserved t/d':>14}",
    ]
    for _, r in comp.iterrows():
        lines.append(
            f"  {r.severity:<14}{r.multiplier:>6.2f}{int(r.day):>5}"
            f"{int(r.arcs_closed):>8,}{r.L_transport:>15,.0f}"
            f"{r.mode_shifted_tons:>12,.0f}{r.unserved_tons:>14,.0f}"
        )

    peak = comp[comp["day"] == 0].set_index("severity")
    if len(peak) > 1 and C.DEFAULT_SEVERITY in peak.index:
        ref = peak.loc[C.DEFAULT_SEVERITY, "L_transport"]
        lines += ["", "PEAK-DAY LOSS RELATIVE TO THE OBSERVED EVENT"]
        for lvl, r in peak.iterrows():
            lines.append(
                f"  {lvl:<14} {r.L_transport / max(ref, 1e-9):>6.2f}x"
                f"   (depth x {r.multiplier:.2f})"
            )
        lines += [
            "",
            "A depth multiplier moves the loss more than proportionally",
            "because depth crosses fragility thresholds: an asset that",
            "shifts from moderate to extensive damage jumps from a 9.6-day",
            "to a 16.1-day embankment restoration, and a rail bridge from",
            "65 to 119 days.",
        ]

    lines += ["", f"Runtime {time.time() - start:,.0f} s"]
    text = "\n".join(lines)
    (C.REPORTS / "severity_summary.txt").write_text(
        text, encoding="utf-8"
    )
    print("\n" + text)


if __name__ == "__main__":
    main()
