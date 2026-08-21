"""
Where freight actually goes on each day of the recovery.

One panel per day showing three things at once:

    red     arcs still shut that day
    orange  arcs that GAINED freight against the baseline
    blue    arcs that LOST freight against the baseline

Stage 6 only kept arc flows for the worst day, so this re-solves the
assignment for each day it needs.  It skips the per-OD skim, which is the
expensive part, and keeps only the arc flow vector -- so it costs roughly a
quarter of a full Stage 6 run.  The flows are written to disk so this never
has to be repeated.

    python3 scripts/10_diversion_flows.py

Outputs  outputs/disruption/arc_flows_day{D}.csv
         outputs/figures/fig9_diversion_by_day.png
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from lib import config as C
from lib import preflight
from lib import demand as D
from lib import guelat as G
from lib import losses as DIS
from lib import network as N


DAYS = [0, 3, 7, 14, 90]

SURFACE = "#fcfcfb"
INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8985"
CLOSED = "#e34948"     # status: out of service
GAINED = "#eb6834"
LOST = "#2a78d6"
BASE = "#dcdbd6"


def flows_for(day, net, demands, arc_rec, term, base_ids, cache):
    """Arc flows on the damaged network, re-solved and cached to disk."""
    path = C.DISRUPTION_OUT / f"arc_flows_day{day}.csv"
    if path.exists():
        d = pd.read_csv(path)
        f = np.zeros(net.n_arcs)
        f[d["arc_id"].to_numpy()] = d["tons_daily"].to_numpy()
        print(f"  day {day:>3}: loaded cached flows")
        return f

    active, arc_closed = DIS.closure_mask(net, base_ids, arc_rec, term, day)

    # NOTE: this only catches days with an IDENTICAL closure pattern. Days
    # 7/14/21 have different closure sets but were verified to produce
    # bit-identical flows, because the arcs that reopen between them lie on
    # no optimal path. That cannot be detected without solving, so day 21
    # is simply omitted rather than re-derived at ~80 min a time.
    key = arc_closed.tobytes()
    if key in cache:
        print(f"  day {day:>3}: identical closure set to day {cache[key][0]},"
              f" reusing")
        f = cache[key][1]
    else:
        t0 = time.time()
        res = G.assign(
            net, demands, active=active, allow_truck_only=True,
            warm_start=None, max_iterations=C.GUELAT_MAX_ITERATIONS,
            gap_tol=C.GUELAT_RELATIVE_GAP_TOL_DISRUPTED,
            verbose=False, label=f"day{day}",
        )
        f = res.arc_flow_total
        cache[key] = (day, f)
        print(f"  day {day:>3}: solved in {time.time() - t0:,.0f}s, "
              f"gap {res.relative_gap:.2e}, {res.iterations} sweeps")

    used = f > 1e-9
    pd.DataFrame(
        {"arc_id": np.flatnonzero(used), "tons_daily": f[used]}
    ).to_csv(path, index=False)
    return f


def main():
    preflight.require(
        C.OD_FILE,
        C.NODES_FILE,
        C.COUNTY_SHP,
        C.BASELINE_DIR / "baseline_arc_flows.csv",
        C.HAZARD_OUT / "helene_arc_recovery.csv",
    )
    start = time.time()
    net = N.load_network(verbose=False)
    od = D.build_od_pairs()
    demands = D.build_demands(net, od)

    arc_rec = pd.read_csv(C.HAZARD_OUT / "helene_arc_recovery.csv")
    term = pd.DataFrame(columns=["transfer_id", "recovery_days"])
    base_ids = DIS.base_edge_ids(net)

    arcs = pd.read_csv(C.BASELINE_DIR / "baseline_arc_flows.csv",
                       low_memory=False)
    baseline = np.zeros(net.n_arcs)
    baseline[arcs["arc_id"].to_numpy()] = arcs["tons_daily_total"].to_numpy()

    print("Solving each day (arc flows only, no per-OD skim)")
    cache = {}
    flows = {d: flows_for(d, net, demands, arc_rec, term, base_ids, cache)
             for d in DAYS}

    # ---- geometry ----------------------------------------------------
    nodes = pd.read_csv(C.NODES_FILE, usecols=["node_id", "x", "y"])
    nodes["node_id"] = nodes["node_id"].astype(str)
    xy = nodes.set_index("node_id")[["x", "y"]]
    ux = xy.reindex(net.node_ids[net.arc_u]).to_numpy()
    vx = xy.reindex(net.node_ids[net.arc_v]).to_numpy()
    good = np.isfinite(ux).all(1) & np.isfinite(vx).all(1)
    physical = (~net.arc_is_transfer) & good

    import geopandas as gpd
    counties = gpd.read_file(C.COUNTY_SHP).to_crs(C.PROJECT_CRS)
    va = counties[counties["STATEFP"] == "51"]
    va_outline = va.dissolve()
    x0, y0, x1, y1 = va.total_bounds
    pad = 320_000
    x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad

    def segs(mask):
        return np.stack([ux[mask], vx[mask]], axis=1)

    # ---- figure ------------------------------------------------------
    n = len(DAYS)
    fig, axes = plt.subplots(
        (n + 1) // 2, 2, figsize=(17, 6.0 * ((n + 1) // 2)),
        gridspec_kw={"hspace": 0.06, "wspace": 0.03},
    )
    axes = np.atleast_1d(axes).ravel()

    for ax, day in zip(axes, DAYS):
        f = flows[day]
        delta = f - baseline
        _, arc_closed = DIS.closure_mask(net, base_ids, arc_rec, term, day)

        counties.plot(ax=ax, facecolor="#f6f5f2", edgecolor="#ecebe7",
                      linewidth=0.3, zorder=1)
        va_outline.plot(ax=ax, facecolor="none", edgecolor="#3d3c39",
                        linewidth=1.6, zorder=7)

        # faint backdrop of the loaded baseline network
        bg = physical & (baseline > 1.0)
        ax.add_collection(LineCollection(
            segs(bg), linewidths=0.18, colors=BASE, alpha=0.7, zorder=2))

        mx = max(np.abs(delta[physical]).max(), 1.0)
        for sign, colour, z in ((-1, LOST, 3), (1, GAINED, 4)):
            m = physical & (np.sign(delta) == sign) & (np.abs(delta) > 1.0)
            if not m.any():
                continue
            w = 0.35 + 3.6 * (np.log1p(np.abs(delta[m])) / np.log1p(mx))
            ax.add_collection(LineCollection(
                segs(m), linewidths=w, colors=colour, alpha=0.75, zorder=z))

        # closures drawn last, heavier and at constant width so they read as
        # a different KIND of thing rather than just another hue
        m = physical & arc_closed
        if m.any():
            ax.add_collection(LineCollection(
                segs(m), linewidths=2.6, colors=CLOSED, alpha=0.95, zorder=6))

        n_closed = int((arc_rec["arc_recovery_days"] > day).sum())
        gained = float(delta[physical & (delta > 0)].sum())
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(
            f"Day {day}",
            color=INK, fontsize=15, loc="left", fontweight="700", pad=2)
        ax.text(
            0.0, 0.965,
            f"{n_closed:,} arcs shut   ·   {gained:,.0f} tons/day diverted",
            transform=ax.transAxes, color=INK2, fontsize=10.5, va="top")

    for ax in axes[len(DAYS):]:
        ax.axis("off")

    handles = [
        plt.Line2D([], [], color=CLOSED, lw=3.0, label="closed by the flood"),
        plt.Line2D([], [], color=GAINED, lw=2.5, label="gained freight"),
        plt.Line2D([], [], color=LOST, lw=2.5, label="lost freight"),
        plt.Line2D([], [], color=BASE, lw=1.5, label="baseline network"),
        plt.Line2D([], [], color="#3d3c39", lw=1.8, label="Virginia"),
    ]
    axes[len(DAYS) - 1].legend(
        handles=handles, frameon=False, loc="lower right",
        labelcolor=INK2, fontsize=11)

    fig.suptitle(
        "Freight rerouting through the recovery, Hurricane Helene\n"
        "line width is the change in tons per day against the baseline",
        color=INK, fontsize=16, fontweight="700", x=0.09, ha="left", y=0.995)

    out = C.OUTPUTS / "figures" / "fig9_diversion_by_day.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"\nWrote {out}")
    print(f"Runtime {time.time() - start:,.0f} s")


if __name__ == "__main__":
    main()
