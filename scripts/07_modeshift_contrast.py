"""
How much of the damage is absorbed by putting freight on trucks?

The main disruption run lets rail freight take an all-road itinerary at a
mode-shift penalty, because that is what shippers actually do.  This
script solves the same network state with that option removed, so the two
halves of the impact can be separated:

    mode shift allowed     freight still moves, but it costs more
    mode shift forbidden   freight that has no rail path does not move

The difference is what the road network is worth to rail freight during
the flood.

Outputs  outputs/disruption/modeshift_contrast.csv
         outputs/disruption/modeshift_contrast.txt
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


CONTRAST_DAYS = [0]


def main():
    preflight.require(
        C.OD_FILE,
        C.BASELINE_DIR / "baseline_od_skim.csv",
        C.HAZARD_OUT / "helene_arc_recovery.csv",
    )
    start = time.time()
    C.DISRUPTION_OUT.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("MODE-SHIFT CONTRAST")
    print("=" * 70)

    net = N.load_network(verbose=False)
    od = D.build_od_pairs()
    demands = D.build_demands(net, od)
    od_meta = od[["od_id", "origin_node", "destination_node", "value_per_ton"]]
    baseline_skim = pd.read_csv(C.BASELINE_DIR / "baseline_od_skim.csv")

    arc_rec = pd.read_csv(C.HAZARD_OUT / "helene_arc_recovery.csv")
    term = pd.DataFrame(columns=["transfer_id", "recovery_days"])
    base_ids = DIS.base_edge_ids(net)

    rows = []
    for day in CONTRAST_DAYS:
        n_closed = int((arc_rec["arc_recovery_days"] > day).sum())
        active, _ = DIS.closure_mask(net, base_ids, arc_rec, term, day)
        print(f"\nDAY {day}  ({n_closed:,} arcs closed)")

        for allow in (True, False):
            label = "allowed" if allow else "forbidden"
            res = G.assign(
                net, demands, active=active, allow_truck_only=allow,
                warm_start=None, max_iterations=8,
                gap_tol=C.GUELAT_RELATIVE_GAP_TOL_DISRUPTED,
                verbose=False, label=f"d{day}-{label}",
            )
            sk = S.skim(
                net, demands, res.arc_flow_total, active=active,
                allow_truck_only=allow, verbose=False,
            )
            cmp = DIS.compare(baseline_skim, sk, od_meta)
            rows.append(
                {
                    "day": day,
                    "arcs_closed": n_closed,
                    "mode_shift": label,
                    "L_transport": float(cmp["L_transport"].sum()),
                    "unserved_tons": float(cmp["unserved_tons"].sum()),
                    "mode_shifted_tons": float(
                        cmp.loc[cmp["mode_shifted"], "tons_daily"].sum()
                    ),
                    "unserved_value_usd": float(
                        cmp["unserved_value_usd"].sum()
                    ),
                }
            )
            r = rows[-1]
            print(
                f"  mode shift {label:<10} "
                f"${r['L_transport']:>12,.0f}/day   "
                f"unserved {r['unserved_tons']:>9,.0f} t/d   "
                f"on truck {r['mode_shifted_tons']:>9,.0f} t/d"
            )

    d = pd.DataFrame(rows)
    d.to_csv(C.DISRUPTION_OUT / "modeshift_contrast.csv", index=False)

    lines = [
        "MODE-SHIFT CONTRAST",
        "=" * 60,
        "",
        "The same disrupted network solved with and without the option of",
        "moving rail freight by truck.",
        "",
        f"  {'day':>5}{'closed':>9}{'mode shift':>13}"
        f"{'$ / day':>14}{'unserved t/d':>15}{'on truck t/d':>15}",
    ]
    for _, r in d.iterrows():
        lines.append(
            f"  {int(r.day):>5}{int(r.arcs_closed):>9,}{r.mode_shift:>13}"
            f"{r.L_transport:>14,.0f}{r.unserved_tons:>15,.0f}"
            f"{r.mode_shifted_tons:>15,.0f}"
        )

    lines += ["", "WHAT THE ROAD NETWORK IS WORTH DURING THE FLOOD"]
    for day in CONTRAST_DAYS:
        a = d[(d.day == day) & (d.mode_shift == "allowed")].iloc[0]
        f = d[(d.day == day) & (d.mode_shift == "forbidden")].iloc[0]
        rescued = f.unserved_tons - a.unserved_tons
        lines += [
            f"  day {day}:",
            f"    freight stranded without a truck option "
            f"{f.unserved_tons:,.0f} tons/day",
            f"    freight stranded with one              "
            f"{a.unserved_tons:,.0f} tons/day",
            f"    rescued by shifting to road            "
            f"{rescued:,.0f} tons/day",
            f"    extra transport cost of doing so       "
            f"${a.L_transport - f.L_transport:,.0f} per day",
        ]

    lines += [
        "",
        "Read this as the price of the substitution, not a free rescue:",
        "trucking is 3.4x more expensive per ton-kilometre than rail, so",
        "the freight that keeps moving does so at a materially higher cost.",
        "",
        f"Runtime {time.time() - start:,.0f} s",
    ]

    text = "\n".join(lines)
    (C.REPORTS / "modeshift_contrast.txt").write_text(
        text, encoding="utf-8"
    )
    print("\n" + text)


if __name__ == "__main__":
    main()
