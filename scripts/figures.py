"""
Every figure in the project, in one place.

    python3 scripts/figures.py                 # all of them
    python3 scripts/figures.py losses timeline # just these

Available: convergence, baseline, modal, footprint, timeline, losses,
diversion, severity, critical, tonnage, network, perday.

Each function reads what earlier pipeline stages wrote and skips itself
with a message if those files are not there yet, so this is safe to run at
any point.

Colour: a fixed categorical order, assigned by entity and never cycled, so
a commodity or a mode keeps its hue across every figure. No chart carries
two y-scales.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import config as C

FIG_DIR = C.OUTPUTS / "figures"

# ---- validated categorical order, assigned by entity, never cycled ----
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4",
          "#008300", "#4a3aa7", "#e34948"]

COMMODITY_COLOR = {
    "sctg1519": SERIES[0],
    "sctg2033": SERIES[1],
    "sctg0109": SERIES[2],
    "sctg3499": SERIES[3],
    "sctg1014": SERIES[4],
}
SHORT_LABEL = {
    "sctg0109": "Agricultural",
    "sctg1014": "Gravel & mining",
    "sctg1519": "Coal & energy",
    "sctg2033": "Chemicals, wood, metals",
    "sctg3499": "Manufactured & mixed",
}

MODE_COLOR = {"rail": SERIES[0], "road": SERIES[1], "water": SERIES[2],
              "transfer": SERIES[6]}
LOSS_COLOR = {
    "line-haul": SERIES[0],     # blue
    "transfer": SERIES[4],      # pink -- the only component that goes negative
    "delay": SERIES[2],         # aqua
    "mode shift": SERIES[3],    # yellow
}

INK = "#0b0b0b"
INK2 = "#52514e"
INK3 = "#8a8985"
GRID = "#e6e5e1"
SURFACE = "#fcfcfb"

BLUE_RAMP = LinearSegmentedColormap.from_list(
    "flow", ["#dce9f8", "#9cc3ee", "#5b9ce4", "#2a78d6", "#17457d"]
)


def style(ax, title=None, xlabel=None, ylabel=None):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=3, width=0.8)
    ax.grid(True, color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=INK, fontsize=12, loc="left", pad=12,
                     fontweight="600")
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=10)


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"  wrote {path.name}")


def _nodes():
    n = pd.read_csv(C.NODES_FILE, usecols=["node_id", "x", "y"])
    n["node_id"] = n["node_id"].astype(str)
    return n.set_index("node_id")[["x", "y"]]


def _va_bounds(pad=250_000):
    import geopandas as gpd
    c = gpd.read_file(C.COUNTY_SHP).to_crs(C.PROJECT_CRS)
    va = c[c["STATEFP"] == "51"]
    x0, y0, x1, y1 = va.total_bounds
    return x0 - pad, y0 - pad, x1 + pad, y1 + pad


# ---- constants used by the merged-in figure functions -------------------
LONG_RESTORATION_DAYS = 21
CRITICAL = SERIES[0]
GREY = "#cfcec9"
SERVED = SERIES[0]
UNSERVED = "#c9c8c3"
TERMINAL = SERIES[6]
CLOSED = SERIES[7]
GAINED = SERIES[1]
LOST = SERIES[0]
BASE = "#dcdbd6"
SHORT = SHORT_LABEL

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location(
    "disruption", Path(__file__).resolve().parent / "04_disruption_losses.py")
DIS = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(DIS)

from lib import network as N


def fig_convergence():
    f = C.BASELINE_DIR / "baseline_convergence.csv"
    if not f.exists():
        print("  skip convergence (no baseline)")
        return
    d = pd.read_csv(f)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.semilogy(d["iteration"], d["relative_gap"], color=SERIES[0],
                linewidth=2, marker="o", markersize=5,
                markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=3)
    ax.axhline(C.GUELAT_RELATIVE_GAP_TOL, color=INK3, linewidth=1.2,
               linestyle="--", zorder=2)
    ax.annotate(
        f"tolerance {C.GUELAT_RELATIVE_GAP_TOL:.0e}",
        xy=(d["iteration"].iloc[0], C.GUELAT_RELATIVE_GAP_TOL),
        xytext=(2, 6), textcoords="offset points",
        ha="left", color=INK2, fontsize=9,
    )
    last = d.iloc[-1]
    ax.annotate(
        f"{last['relative_gap']:.1e}",
        xy=(last["iteration"], last["relative_gap"]),
        xytext=(6, 0), textcoords="offset points",
        color=INK, fontsize=10, fontweight="600", va="center",
    )
    style(ax, "Gauss-Seidel-Linear Approximation converges in 10 sweeps",
          "Gauss-Seidel sweep", "Relative gap")
    ax.set_xticks(d["iteration"])
    save(fig, "fig1_convergence.png")


def fig_baseline_flows():
    f = C.BASELINE_DIR / "baseline_arc_flows.csv"
    if not f.exists():
        print("  skip baseline flow map")
        return
    d = pd.read_csv(f)
    d = d[~d["is_transfer"] & (d["tons_daily_total"] > 1.0)]
    xy = _nodes()
    d = d.join(xy, on="from_node").rename(columns={"x": "x1", "y": "y1"})
    d = d.join(xy, on="to_node").rename(columns={"x": "x2", "y": "y2"})
    d = d.dropna(subset=["x1", "y1", "x2", "y2"])

    fig, ax = plt.subplots(figsize=(13, 8))
    for mode in ("road", "rail"):
        g = d[d["mode"] == mode]
        if g.empty:
            continue
        v = g["tons_daily_total"].to_numpy()
        lw = 0.25 + 3.4 * (np.log1p(v) / np.log1p(v.max()))
        segs = np.stack(
            [g[["x1", "y1"]].to_numpy(), g[["x2", "y2"]].to_numpy()], axis=1
        )
        ax.add_collection(
            LineCollection(segs, linewidths=lw, colors=MODE_COLOR[mode],
                           alpha=0.75 if mode == "rail" else 0.45,
                           zorder=3 if mode == "rail" else 2)
        )
    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_facecolor(SURFACE)
    ax.axis("off")
    rail_t = d.loc[d["mode"] == "rail", "tons_daily_total"]
    ax.set_title(
        "Baseline commodity flows, Guélat assignment\n"
        f"{len(d):,} loaded arcs   |   rail carries 74.7% of ton-kilometres",
        color=INK, fontsize=13, loc="left", fontweight="600",
    )
    handles = [
        plt.Line2D([], [], color=MODE_COLOR["rail"], lw=2.5, label="rail"),
        plt.Line2D([], [], color=MODE_COLOR["road"], lw=2.5,
                   label="road access and egress"),
    ]
    ax.legend(handles=handles, frameon=False, loc="lower left",
              labelcolor=INK2, fontsize=10)
    save(fig, "fig2_baseline_flows.png")


def fig_modal_split():
    f = C.BASELINE_DIR / "baseline_od_skim.csv"
    if not f.exists():
        print("  skip modal split")
        return
    d = pd.read_csv(f)
    d = d[d["itinerary"] != "unserved"]

    fig, axes = plt.subplots(
        1, 2, figsize=(14, 4.8),
        gridspec_kw={"width_ratios": [1, 1.9], "wspace": 0.42},
    )

    ax = axes[0]
    vals = [0.010, 0.747]
    labels = ["Feasibility loading\n(travel time only)",
              "Guélat assignment\n(money + time)"]
    bars = ax.bar(labels, vals, color=[INK3, SERIES[0]], width=0.55,
                  zorder=3)
    for b, v in zip(bars, vals):
        ax.annotate(f"{v:.1%}", (b.get_x() + b.get_width() / 2, v),
                    xytext=(0, 5), textcoords="offset points",
                    ha="center", color=INK, fontsize=11, fontweight="600")
    ax.set_ylim(0, 0.88)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    style(ax, "Rail share of ton-kilometres", None, "Share of ton-km")
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    order = sorted(d["commodity_group"].unique(),
                   key=lambda p: -d.loc[d["commodity_group"] == p,
                                        "tons_daily"].sum())
    rail, road = [], []
    for p in order:
        g = d[d["commodity_group"] == p]
        w = g["tons_daily"]
        rail.append(float((g["rail_km"] * w).sum() / w.sum()))
        road.append(float((g["road_km"] * w).sum() / w.sum()))
    y = np.arange(len(order))
    ax.barh(y, rail, color=MODE_COLOR["rail"], height=0.55, zorder=3,
            label="rail line-haul")
    ax.barh(y, road, left=np.array(rail) + 12, color=MODE_COLOR["road"],
            height=0.55, zorder=3, label="road access + egress")
    for i, (r, o) in enumerate(zip(rail, road)):
        ax.annotate(f"{r:,.0f}", (r / 2, i), ha="center", va="center",
                    color=SURFACE, fontsize=9, fontweight="600")
        ax.annotate(f"+{o:,.0f} road", (r + 12 + o + 30, i), va="center",
                    color=INK2, fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels(
        [SHORT_LABEL[p] for p in order], fontsize=9
    )
    ax.invert_yaxis()
    ax.set_xlim(0, (np.array(rail) + np.array(road)).max() * 1.30)
    style(ax, "Average itinerary by commodity group",
          "Kilometres per ton (rail line-haul, then road)")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16),
              labelcolor=INK2, fontsize=9, ncol=2)
    save(fig, "fig3_modal_split.png")


def fig_footprint():
    import geopandas as gpd
    fp = C.HAZARD_OUT / "helene_footprint_counties.csv"
    hp = C.HAZARD_OUT / "helene_hazard_points.csv"
    if not (fp.exists() and hp.exists()):
        print("  skip footprint map")
        return

    foot = pd.read_csv(fp, dtype={"fips": str})
    pts = pd.read_csv(hp)
    counties = gpd.read_file(C.COUNTY_SHP).to_crs(C.PROJECT_CRS)
    counties["fips"] = (
        counties["STATEFP"].str.zfill(2) + counties["COUNTYFP"].str.zfill(3)
    )
    va = counties[counties["STATEFP"] == "51"]
    fg = counties.merge(foot[["fips", "intensity", "county"]], on="fips")

    fig, ax = plt.subplots(figsize=(13, 7))
    va.plot(ax=ax, facecolor="#f2f1ed", edgecolor="#dcdbd6", linewidth=0.4,
            zorder=1)
    fg.plot(ax=ax, column="intensity", cmap=BLUE_RAMP, edgecolor="#c8c7c2",
            linewidth=0.5, zorder=2, alpha=0.85,
            legend=True,
            legend_kwds={"label": "Event intensity multiplier",
                         "shrink": 0.55, "pad": 0.01})

    dmg = pts[pts["damage_state"] != "none"]
    for mode, marker, size in (("rail", "o", 9), ("road", "s", 5)):
        g = dmg[dmg["mode"] == mode]
        if g.empty:
            continue
        ax.scatter(g["x"], g["y"], s=size, marker=marker,
                   c=MODE_COLOR[mode], edgecolors=SURFACE, linewidths=0.3,
                   zorder=4, label=f"damaged {mode} ({len(g):,} points)")

    hwm = C.HAZARD_DIR / "hwm_helene_va.csv"
    if hwm.exists():
        h = pd.read_csv(hwm, low_memory=False)
        hg = gpd.GeoDataFrame(
            h, geometry=gpd.points_from_xy(h["longitude"], h["latitude"]),
            crs="EPSG:4326").to_crs(C.PROJECT_CRS)
        ax.scatter(hg.geometry.x, hg.geometry.y, s=26, marker="^",
                   facecolor="none", edgecolors=SERIES[7], linewidths=1.1,
                   zorder=5, label=f"USGS high-water mark ({len(hg)})")

    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(
        f"{C.SCENARIO_LABEL}\n"
        f"{len(foot)} Virginia counties flooded   |   "
        f"{len(dmg):,} damaged hazard points on the freight network",
        color=INK, fontsize=13, loc="left", fontweight="600",
    )
    ax.legend(frameon=False, loc="lower left", labelcolor=INK2, fontsize=9,
              scatterpoints=1)
    save(fig, "fig4_flood_footprint.png")


def fig_timeline():
    f = C.DISRUPTION_OUT / "disruption_daily.csv"
    if not f.exists():
        print("  skip recovery timeline")
        return
    d = pd.read_csv(f)
    by_day = d.groupby("day").agg(
        arcs_closed=("arcs_closed", "first"),
        L_transport=("L_transport", "sum"),
        unserved=("unserved_tons", "sum"),
        shifted=("mode_shifted_tons", "sum"),
    ).reset_index()

    # Two stacked panels sharing one x-axis rather than two y-scales.
    fig, axes = plt.subplots(3, 1, figsize=(9, 8.5), sharex=True,
                             gridspec_kw={"hspace": 0.28})

    ax = axes[0]
    ax.step(by_day["day"], by_day["arcs_closed"], where="post",
            color=SERIES[7], linewidth=2, zorder=3)
    ax.fill_between(by_day["day"], by_day["arcs_closed"], step="post",
                    color=SERIES[7], alpha=0.12, zorder=2)
    style(ax, "Network out of service", None, "Arcs closed")

    ax = axes[1]
    ax.step(by_day["day"], by_day["L_transport"], where="post",
            color=SERIES[1], linewidth=2, zorder=3)
    ax.fill_between(by_day["day"], by_day["L_transport"], step="post",
                    color=SERIES[1], alpha=0.12, zorder=2)
    style(ax, "Additional freight transport cost", None, "US$ per day")
    ax.yaxis.set_major_formatter(lambda v, _: f"${v:,.0f}")

    ax = axes[2]
    ax.step(by_day["day"], by_day["shifted"], where="post",
            color=SERIES[2], linewidth=2, zorder=3, label="shifted to truck")
    ax.step(by_day["day"], by_day["unserved"], where="post",
            color=SERIES[3], linewidth=2, zorder=3, label="no itinerary")
    style(ax, "Freight displaced from rail", "Days after the flood",
          "Tons per day")
    ax.legend(frameon=False, labelcolor=INK2, fontsize=9)
    save(fig, "fig5_recovery_timeline.png")


def fig_losses():
    f = C.DISRUPTION_OUT / "disruption_totals_by_commodity.csv"
    if not f.exists():
        print("  skip loss decomposition")
        return
    d = pd.read_csv(f).sort_values("L_transport_usd", ascending=False)

    comps = [
        ("L_linehaul_usd", "line-haul"),
        ("L_transfer_usd", "transfer"),
        ("L_delay_usd", "delay"),
        ("L_modeshift_usd", "mode shift"),
    ]

    # Grouped, not stacked. Stacking made the negative transfer component
    # read as a separate category; here every bar starts at zero, so a
    # component below the line is obviously a saving in the same units.
    x = np.arange(len(d))
    w = 0.20
    fig, ax = plt.subplots(figsize=(12, 6.2))

    for k, (col, label) in enumerate(comps):
        v = d[col].to_numpy()
        pos = x + (k - 1.5) * w
        ax.bar(pos, v, width=w * 0.9, color=LOSS_COLOR[label], label=label,
               zorder=3)
        for xi, vi in zip(pos, v):
            ax.annotate(
                f"{vi / 1e6:,.1f}", (xi, vi),
                xytext=(0, 4 if vi >= 0 else -13), textcoords="offset points",
                ha="center", color=INK2, fontsize=8.5)

    ax.axhline(0, color=INK, linewidth=1.1, zorder=4)

    for i, r in enumerate(d.itertuples()):
        ax.annotate(
            f"net ${r.L_transport_usd / 1e6:,.1f}M",
            (i, d[[c for c, _ in comps]].to_numpy()[i].max()),
            xytext=(0, 30), textcoords="offset points", ha="center",
            color=INK, fontsize=11, fontweight="700")

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABEL.get(g, str(g)).replace(", ", ",\n")
                        for g in d["commodity_group"]], fontsize=10)
    style(ax, None, None, "US$ millions")
    ax.set_title(
        f"Economic loss from rerouting, {C.ANALYSIS_HORIZON_DAYS}-day horizon",
        color=INK, fontsize=14, loc="left", pad=38, fontweight="700")
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1e6:,.0f}")
    lo = min(0, d[[c for c, _ in comps]].to_numpy().min())
    hi = d[[c for c, _ in comps]].to_numpy().max()
    ax.set_ylim(lo * 1.35, hi * 1.30)
    ax.text(0.0, 1.02,
            "Bars below zero are savings: freight pushed onto trucks stops "
            "paying intermodal transfer charges.",
            transform=ax.transAxes, color=INK2, fontsize=10.5, va="bottom")
    ax.legend(frameon=False, loc="upper right", labelcolor=INK2, fontsize=10,
              ncol=4)
    save(fig, "fig6_loss_decomposition.png")


def fig_diversion():
    f = C.DISRUPTION_OUT / "disruption_arc_diversion.csv"
    if not f.exists():
        print("  skip diversion map")
        return
    d = pd.read_csv(f)
    d = d[d["mode"].isin(["rail", "road"])]
    d = d[d["delta_tons_daily"].abs() > 1.0]
    if d.empty:
        print("  skip diversion map (no material diversion)")
        return

    # Endpoints come from the network itself, not from the baseline flow
    # table: an arc that gained freight under disruption may have carried
    # none in the baseline and so would be missing from that file.
    from lib import network as NET
    net = NET.load_network(verbose=False)
    ends = pd.DataFrame(
        {
            "arc_id": np.arange(net.n_arcs),
            "from_node": net.node_ids[net.arc_u],
            "to_node": net.node_ids[net.arc_v],
        }
    )
    d = d.merge(ends, on="arc_id", how="left").dropna(
        subset=["from_node", "to_node"]
    )
    xy = _nodes()
    d = d.join(xy, on="from_node").rename(columns={"x": "x1", "y": "y1"})
    d = d.join(xy, on="to_node").rename(columns={"x": "x2", "y": "y2"})
    d = d.dropna(subset=["x1", "y1", "x2", "y2"])

    fig, ax = plt.subplots(figsize=(13, 7.5))
    mx = d["delta_tons_daily"].abs().max()
    for sign, color, label in (
        (1, SERIES[1], "gained freight"),
        (-1, SERIES[0], "lost freight"),
    ):
        g = d[np.sign(d["delta_tons_daily"]) == sign]
        if g.empty:
            continue
        v = g["delta_tons_daily"].abs().to_numpy()
        lw = 0.3 + 4.0 * (np.log1p(v) / np.log1p(mx))
        segs = np.stack(
            [g[["x1", "y1"]].to_numpy(), g[["x2", "y2"]].to_numpy()], axis=1
        )
        ax.add_collection(
            LineCollection(segs, linewidths=lw, colors=color, alpha=0.7,
                           zorder=3, label=label)
        )
    x0, y0, x1, y1 = _va_bounds()
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(
        "Freight rerouting on the worst day of the flood\n"
        "line width is the change in tons per day against the baseline",
        color=INK, fontsize=13, loc="left", fontweight="600",
    )
    handles = [
        plt.Line2D([], [], color=SERIES[1], lw=2.5, label="gained freight"),
        plt.Line2D([], [], color=SERIES[0], lw=2.5, label="lost freight"),
    ]
    ax.legend(handles=handles, frameon=False, loc="lower left",
              labelcolor=INK2, fontsize=10)
    save(fig, "fig7_diversion.png")


def fig_severity():
    f = C.DISRUPTION_OUT / "severity_comparison.csv"
    if not f.exists():
        print("  skip severity sweep")
        return
    d = pd.read_csv(f)
    days = sorted(d["day"].unique())
    levels = [l for l in C.SEVERITY_LEVELS if l in set(d["severity"])]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6),
                             gridspec_kw={"wspace": 0.28})

    x = np.arange(len(days))
    width = 0.8 / max(len(levels), 1)

    for ax, col, title, unit in (
        (axes[0], "L_transport",
         "Additional transport cost", "US$ per day"),
        (axes[1], "unserved_tons",
         "Freight with no itinerary", "Tons per day"),
    ):
        for k, lvl in enumerate(levels):
            g = d[d["severity"] == lvl].set_index("day").reindex(days)
            ax.bar(x + (k - (len(levels) - 1) / 2) * width,
                   g[col].fillna(0).to_numpy(), width=width * 0.9,
                   color=SERIES[k], zorder=3,
                   label=f"{lvl.split('_')[1]} "
                         f"(x{C.SEVERITY_LEVELS[lvl]:.2f})")
        ax.set_xticks(x)
        ax.set_xticklabels([f"day {t}" for t in days])
        style(ax, title, None, unit)
        ax.grid(axis="x", visible=False)
        if col == "L_transport":
            ax.yaxis.set_major_formatter(lambda v, _: f"${v:,.0f}")

    axes[0].legend(frameon=False, labelcolor=INK2, fontsize=9,
                   title="modelled flood depth", title_fontsize=9)
    save(fig, "fig8_severity.png")


def fig_critical_map():
    if not (C.HAZARD_OUT / "helene_arc_recovery.csv").exists():
        print("  skip critical infrastructure map (no hazard stage)")
        return
    net = N.load_network(verbose=False)
    arc_rec = pd.read_csv(C.HAZARD_OUT / "helene_arc_recovery.csv")

    base_ids = pd.Series(net.arc_edge_id).str.replace(
        "::rev", "", regex=False
    ).to_numpy()
    crit_edges = set(
        arc_rec.loc[arc_rec["arc_recovery_days"] > LONG_RESTORATION_DAYS,
                    "edge_id"].astype(str)
    )
    is_crit = np.isin(base_ids, list(crit_edges))

    nodes = pd.read_csv(C.NODES_FILE, usecols=["node_id", "x", "y"])
    nodes["node_id"] = nodes["node_id"].astype(str)
    xy = nodes.set_index("node_id")[["x", "y"]]
    ux = xy.reindex(net.node_ids[net.arc_u]).to_numpy()
    vx = xy.reindex(net.node_ids[net.arc_v]).to_numpy()
    ok = np.isfinite(ux).all(1) & np.isfinite(vx).all(1)
    physical = (~net.arc_is_transfer) & ok

    def segs(m):
        return np.stack([ux[m], vx[m]], axis=1)

    import geopandas as gpd
    counties = gpd.read_file(C.COUNTY_SHP).to_crs(C.PROJECT_CRS)
    va = counties[counties["STATEFP"] == "51"]
    x0, y0, x1, y1 = va.total_bounds
    pad = 90_000

    fig, ax = plt.subplots(figsize=(16, 8.6))
    counties.plot(ax=ax, facecolor="#f6f5f2", edgecolor="#e8e7e3",
                  linewidth=0.4, zorder=1)
    va.plot(ax=ax, facecolor="none", edgecolor="#c9c8c3", linewidth=0.8,
            zorder=2)

    rest = physical & ~is_crit
    ax.add_collection(LineCollection(
        segs(rest), linewidths=0.45, colors=GREY, alpha=0.9, zorder=3))

    crit = physical & is_crit
    ax.add_collection(LineCollection(
        segs(crit), linewidths=3.4, colors=CRITICAL, alpha=0.95, zorder=5))

    n_bridges = int(
        (arc_rec.loc[arc_rec["arc_recovery_days"] > LONG_RESTORATION_DAYS,
                     "asset_class"] == "rail_bridge").sum()
    )
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y0 - pad, y1 + pad)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(
        "Critical freight infrastructure, Hurricane Helene",
        color=INK, fontsize=20, loc="left", fontweight="700", pad=14)
    ax.text(
        0.0, 1.012,
        f"{len(crit_edges)} rail structures ({n_bridges} of them bridges) "
        f"still shut after {LONG_RESTORATION_DAYS} days   ·   "
        r"worth \$151,703/day, \$17.0M over the outage",
        transform=ax.transAxes, color=INK2, fontsize=12.5, va="bottom")
    ax.text(
        0.0, -0.02,
        "Critical for this event: these are the structures Helene damaged "
        "whose slow restoration set the freight cost.\nThey are worth that "
        "amount collectively — no single county's structures are worth "
        "anything on their own.",
        transform=ax.transAxes, color=INK2, fontsize=11, va="top")

    handles = [
        plt.Line2D([], [], color=CRITICAL, lw=3.6,
                   label="critical (restoration > 21 days)"),
        plt.Line2D([], [], color=GREY, lw=1.8,
                   label="rest of the freight network"),
    ]
    ax.legend(handles=handles, frameon=False, loc="lower right",
              labelcolor=INK2, fontsize=12.5)

    out = C.OUTPUTS / "figures" / "fig10_critical_infrastructure.png"
    fig.savefig(out, dpi=190, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")
    print(f"  critical edges {len(crit_edges)}  -> {int(crit.sum())} arcs")


def fig_commodity_tonnage():
    if not (C.BASELINE_DIR / "baseline_od_skim.csv").exists():
        print("  skip commodity tonnage (no baseline)")
        return
    sk = pd.read_csv(C.BASELINE_DIR / "baseline_od_skim.csv")
    g = sk.groupby("commodity_group").apply(
        lambda x: pd.Series({
            "demand": x["tons_daily"].sum(),
            "served": x.loc[x["itinerary"] != "unserved", "tons_daily"].sum(),
        }),
        include_groups=False,
    ).reset_index()
    g["unserved"] = g["demand"] - g["served"]
    g = g.sort_values("demand", ascending=False)
    total = g["demand"].sum()

    x = np.arange(len(g))
    fig, ax = plt.subplots(figsize=(10.5, 6.2))

    ax.bar(x, g["served"], width=0.58, color=SERVED, zorder=3,
           label="routed by the model")
    ax.bar(x, g["unserved"], bottom=g["served"], width=0.58, color=UNSERVED,
           zorder=3, label="no feasible itinerary")

    for i, r in enumerate(g.itertuples()):
        ax.annotate(
            f"{r.demand:,.0f} t/d",
            (i, r.demand), xytext=(0, 14), textcoords="offset points",
            ha="center", color=INK, fontsize=11, fontweight="600")
        ax.annotate(
            f"{100 * r.demand / total:.1f}%",
            (i, r.demand), xytext=(0, 2), textcoords="offset points",
            ha="center", color=INK2, fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels(
        [SHORT.get(c, c).replace(", ", ",\n").replace(" & ", " &\n")
         for c in g["commodity_group"]], fontsize=10.5)
    ax.set_ylim(0, g["demand"].max() * 1.18)
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=10, length=3, width=0.8)
    ax.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.set_ylabel("Tons per day", color=INK2, fontsize=11)
    ax.set_title(
        "Rail freight demand by commodity group",
        color=INK, fontsize=15, loc="left", fontweight="700", pad=34)
    ax.text(0.0, 1.015,
            f"Virginia-anchored FAF rail-mode demand, 2022 — "
            f"{total:,.0f} tons/day in total",
            transform=ax.transAxes, color=INK2, fontsize=11, va="bottom")
    ax.legend(frameon=False, loc="upper right", labelcolor=INK2, fontsize=10.5)

    out = C.OUTPUTS / "figures" / "fig11_commodity_tonnage.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=190, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)

    print(f"wrote {out.name}\n")
    print(f"  {'commodity':<26}{'demand':>10}{'routed':>10}{'unrouted':>10}{'share':>8}")
    for r in g.itertuples():
        print(f"  {SHORT.get(r.commodity_group, r.commodity_group):<26}"
              f"{r.demand:>10,.0f}{r.served:>10,.0f}{r.unserved:>10,.0f}"
              f"{100 * r.demand / total:>7.1f}%")
    print(f"  {'TOTAL':<26}{total:>10,.0f}{g.served.sum():>10,.0f}"
          f"{g.unserved.sum():>10,.0f}")


def fig_network_maps():
    if not C.COUNTY_SHP.exists():
        print("  skip network maps (no county boundaries)")
        return
    net = N.load_network(verbose=False)

    nodes = pd.read_csv(C.NODES_FILE, usecols=["node_id", "x", "y"])
    nodes["node_id"] = nodes["node_id"].astype(str)
    xy = nodes.set_index("node_id")[["x", "y"]]
    ux = xy.reindex(net.node_ids[net.arc_u]).to_numpy()
    vx = xy.reindex(net.node_ids[net.arc_v]).to_numpy()
    ok = np.isfinite(ux).all(1) & np.isfinite(vx).all(1)

    # each edge became a pair of opposed arcs; draw one of each pair
    once = ok & (~net.arc_is_transfer) & (net.arc_u < net.arc_v)

    import geopandas as gpd
    # Alaska and Hawaii sit thousands of km from CONUS and would compress
    # the continental network into a corner of the frame.
    NON_CONUS = {"02", "15", "60", "66", "69", "72", "78"}
    counties = gpd.read_file(C.COUNTY_SHP).to_crs(C.PROJECT_CRS)
    counties = counties[~counties["STATEFP"].isin(NON_CONUS)]
    states = counties.dissolve(by="STATEFP")
    bx0, by0, bx1, by1 = states.total_bounds
    pad = 60_000

    def base(ax):
        states.plot(ax=ax, facecolor="#f6f5f2", edgecolor="#e4e3df",
                    linewidth=0.5, zorder=1)
        ax.set_aspect("equal")
        ax.axis("off")

    def frame(ax):
        ax.set_xlim(bx0 - pad, bx1 + pad)
        ax.set_ylim(by0 - pad, by1 + pad)

    def draw_modes(ax, widths):
        counts = {}
        for mode, w in widths.items():
            m = once & (net.arc_mode == N.MODE_INDEX[mode])
            counts[mode] = int(m.sum())
            if not m.any():
                continue
            segs = np.stack([ux[m], vx[m]], axis=1)
            ax.add_collection(LineCollection(
                segs, linewidths=w, colors=MODE_COLOR[mode], alpha=0.85,
                zorder=3 if mode == "rail" else 2))
        return counts

    # ---------------- fig 12: edges by mode --------------------------
    fig, ax = plt.subplots(figsize=(16, 9.5))
    base(ax)
    counts = draw_modes(ax, {"water": 0.7, "road": 0.35, "rail": 0.45})
    frame(ax)
    ax.set_title("The multimodal freight network",
                 color=INK, fontsize=19, loc="left", fontweight="700", pad=34)
    ax.text(0.0, 1.012,
            "USDOT Draft National Multimodal Freight Network — "
            "the network the assignment routes on",
            transform=ax.transAxes, color=INK2, fontsize=12, va="bottom")
    handles = [
        plt.Line2D([], [], color=MODE_COLOR["rail"], lw=2.6,
                   label=f"rail  ({counts['rail']:,} edges)"),
        plt.Line2D([], [], color=MODE_COLOR["road"], lw=2.6,
                   label=f"road  ({counts['road']:,} edges)"),
        plt.Line2D([], [], color=MODE_COLOR["water"], lw=2.6,
                   label=f"waterway  ({counts['water']:,} edges)"),
    ]
    ax.legend(handles=handles, frameon=False, loc="lower left",
              labelcolor=INK2, fontsize=13)
    out = C.OUTPUTS / "figures" / "fig12_network_by_mode.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=190, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out.name}  " + ", ".join(f"{k} {v:,}" for k, v in counts.items()))

    # ---------------- fig 13: nodes and terminals --------------------
    tr = pd.read_csv(C.TRANSFERS_FILE, low_memory=False)
    term_nodes = set(tr["from_node"].astype(str)) | set(
        tr["to_node"].astype(str))
    tpts = xy.reindex(sorted(term_nodes)).dropna()

    fig, ax = plt.subplots(figsize=(16, 9.5))
    base(ax)
    draw_modes(ax, {"water": 0.5, "road": 0.22, "rail": 0.3})

    nm = pd.read_csv(C.NODES_FILE, usecols=["node_id", "mode", "x", "y"])
    nm["mode"] = nm["mode"].map(N.normalize_mode)
    for mode in ("water", "road", "rail"):
        g = nm[nm["mode"] == mode]
        ax.scatter(g["x"], g["y"], s=0.6, c=MODE_COLOR[mode], alpha=0.45,
                   linewidths=0, zorder=4)

    ax.scatter(tpts["x"], tpts["y"], s=52, marker="o", c=TERMINAL,
               edgecolors=SURFACE, linewidths=1.0, zorder=6)

    frame(ax)
    ax.set_title("Network nodes and intermodal transfer terminals",
                 color=INK, fontsize=19, loc="left", fontweight="700", pad=34)
    ax.text(0.0, 1.012,
            f"{len(nm):,} nodes  ·  "
            f"{tr['terminal_id'].nunique()} BTS intermodal terminals — "
            "the only places freight can change between road and rail",
            transform=ax.transAxes, color=INK2, fontsize=12, va="bottom")

    by_mode = nm["mode"].value_counts()
    handles = [
        plt.Line2D([], [], marker="o", linestyle="none", markersize=9,
                   markerfacecolor=TERMINAL, markeredgecolor=SURFACE,
                   label=f"intermodal terminal  ({tr['terminal_id'].nunique()})"),
        plt.Line2D([], [], marker="o", linestyle="none", markersize=5,
                   color=MODE_COLOR["rail"],
                   label=f"rail node  ({by_mode.get('rail', 0):,})"),
        plt.Line2D([], [], marker="o", linestyle="none", markersize=5,
                   color=MODE_COLOR["road"],
                   label=f"road node  ({by_mode.get('road', 0):,})"),
        plt.Line2D([], [], marker="o", linestyle="none", markersize=5,
                   color=MODE_COLOR["water"],
                   label=f"waterway node  ({by_mode.get('water', 0):,})"),
    ]
    ax.legend(handles=handles, frameon=False, loc="lower left",
              labelcolor=INK2, fontsize=13)
    out = C.OUTPUTS / "figures" / "fig13_network_nodes_terminals.png"
    fig.savefig(out, dpi=190, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out.name}  nodes {len(nm):,}, "
          f"terminals {tr['terminal_id'].nunique()}")


def fig_diversion_per_day():
    if not ((C.HAZARD_OUT / "helene_arc_recovery.csv").exists()
            and (C.BASELINE_DIR / "baseline_arc_flows.csv").exists()):
        print("  skip per-day diversion maps (no hazard or baseline stage)")
        return
    net = N.load_network(verbose=False)
    arc_rec = pd.read_csv(C.HAZARD_OUT / "helene_arc_recovery.csv")
    term = pd.DataFrame(columns=["transfer_id", "recovery_days"])
    base_ids = DIS.base_edge_ids(net)

    arcs = pd.read_csv(C.BASELINE_DIR / "baseline_arc_flows.csv",
                       low_memory=False)
    baseline = np.zeros(net.n_arcs)
    baseline[arcs["arc_id"].to_numpy()] = arcs["tons_daily_total"].to_numpy()

    daily = pd.read_csv(C.DISRUPTION_OUT / "disruption_daily.csv")
    cost = daily.groupby("day")["L_transport"].sum()

    nodes = pd.read_csv(C.NODES_FILE, usecols=["node_id", "x", "y"])
    nodes["node_id"] = nodes["node_id"].astype(str)
    xy = nodes.set_index("node_id")[["x", "y"]]
    ux = xy.reindex(net.node_ids[net.arc_u]).to_numpy()
    vx = xy.reindex(net.node_ids[net.arc_v]).to_numpy()
    good = np.isfinite(ux).all(1) & np.isfinite(vx).all(1)
    physical = (~net.arc_is_transfer) & good

    def segs(mask):
        return np.stack([ux[mask], vx[mask]], axis=1)

    import geopandas as gpd
    counties = gpd.read_file(C.COUNTY_SHP).to_crs(C.PROJECT_CRS)
    va = counties[counties["STATEFP"] == "51"]
    va_outline = va.dissolve()          # single polygon for the state border
    x0, y0, x1, y1 = va.total_bounds
    pad = 320_000
    x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad

    files = sorted(
        C.DISRUPTION_OUT.glob("arc_flows_day*.csv"),
        key=lambda p: int(p.stem.replace("arc_flows_day", "")),
    )
    if not files:
        print("No cached flows yet. Run scripts/10_diversion_flows.py first.")
        return

    for path in files:
        day = int(path.stem.replace("arc_flows_day", ""))
        d = pd.read_csv(path)
        f = np.zeros(net.n_arcs)
        f[d["arc_id"].to_numpy()] = d["tons_daily"].to_numpy()
        delta = f - baseline
        _, arc_closed = DIS.closure_mask(net, base_ids, arc_rec, term, day)

        fig, ax = plt.subplots(figsize=(15, 9.5))
        counties.plot(ax=ax, facecolor="#f6f5f2", edgecolor="#ecebe7",
                      linewidth=0.3, zorder=1)
        # Virginia outlined so the damaged state is locatable against the
        # detours, which run far outside it
        va_outline.plot(ax=ax, facecolor="none", edgecolor="#3d3c39",
                        linewidth=2.0, zorder=7)

        bg = physical & (baseline > 1.0)
        ax.add_collection(LineCollection(
            segs(bg), linewidths=0.2, colors=BASE, alpha=0.75, zorder=2))

        mx = max(np.abs(delta[physical]).max(), 1.0)
        for sign, colour, z in ((-1, LOST, 3), (1, GAINED, 4)):
            m = physical & (np.sign(delta) == sign) & (np.abs(delta) > 1.0)
            if not m.any():
                continue
            w = 0.4 + 4.2 * (np.log1p(np.abs(delta[m])) / np.log1p(mx))
            ax.add_collection(LineCollection(
                segs(m), linewidths=w, colors=colour, alpha=0.8, zorder=z))

        m = physical & arc_closed
        if m.any():
            ax.add_collection(LineCollection(
                segs(m), linewidths=3.0, colors=CLOSED, alpha=0.95, zorder=6))

        n_closed = int((arc_rec["arc_recovery_days"] > day).sum())
        # Summing delta over arcs counts a ton once per arc it crosses, so
        # it is NOT tonnage. Ton-kilometres is the meaningful aggregate.
        gsel = physical & (delta > 0)
        gained_tonkm = float((delta[gsel] * net.arc_length_km[gsel]).sum())
        c = float(cost.get(day, np.nan))
        cost_txt = f"${c:,.0f} per day extra" if np.isfinite(c) else ""

        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(
            f"Day {day} after Hurricane Helene",
            color=INK, fontsize=19, loc="left", fontweight="700", pad=14)
        ax.text(
            0.0, 1.008,
            f"{n_closed:,} arcs still shut   ·   "
            f"{gained_tonkm / 1e6:,.1f}M extra ton-km/day on detour routes"
            + (f"   ·   {cost_txt}" if cost_txt else ""),
            transform=ax.transAxes, color=INK2, fontsize=12, va="bottom")
        ax.text(
            0.0, -0.012,
            "Every colour is measured against normal, undisrupted conditions "
            "— not against the previous day.",
            transform=ax.transAxes, color=INK2, fontsize=11, va="top")

        handles = [
            plt.Line2D([], [], color=CLOSED, lw=3.2,
                       label="closed by the flood"),
            plt.Line2D([], [], color=GAINED, lw=2.6, label="gained freight vs normal"),
            plt.Line2D([], [], color=LOST, lw=2.6, label="lost freight vs normal"),
            plt.Line2D([], [], color=BASE, lw=1.6, label="normal (undisrupted) network"),
            plt.Line2D([], [], color="#3d3c39", lw=2.0, label="Virginia"),
        ]
        leg = ax.legend(handles=handles, loc="lower left", labelcolor=INK2,
                        fontsize=12, frameon=True, framealpha=0.94,
                        edgecolor="#e6e5e1", borderpad=0.9)
        leg.get_frame().set_facecolor(SURFACE)
        leg.set_zorder(10)

        out = C.OUTPUTS / "figures" / f"diversion_day{day}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight", facecolor=SURFACE)
        plt.close(fig)
        print(f"  wrote {out.name}   ({n_closed:,} shut, "
              f"{gained_tonkm / 1e6:,.1f}M extra ton-km/day)")

    have = {int(p.stem.replace("arc_flows_day", "")) for p in files}
    missing = [d for d in (0, 3, 7, 14, 21, 90) if d not in have]
    if missing:
        print(f"\nnot plotted yet (flows still solving): {missing}")


FIGURES = {
    "convergence":   fig_convergence,
    "baseline":      fig_baseline_flows,
    "modal":         fig_modal_split,
    "footprint":     fig_footprint,
    "timeline":      fig_timeline,
    "losses":        fig_losses,
    "diversion":     fig_diversion,
    "severity":      fig_severity,
    "critical":      fig_critical_map,
    "tonnage":       fig_commodity_tonnage,
    "network":       fig_network_maps,
    "perday":        fig_diversion_per_day,
}


def main(names=None):
    chosen = names or list(FIGURES)
    unknown = [n for n in chosen if n not in FIGURES]
    if unknown:
        raise SystemExit(
            f"unknown figure(s): {unknown}\navailable: {list(FIGURES)}")
    print("Figures")
    for n in chosen:
        try:
            FIGURES[n]()
        except FileNotFoundError as exc:
            missing = str(getattr(exc, "filename", exc) or exc)
            missing = missing.replace(str(C.BASE_DIR) + "/", "")
            print(f"  skip {n} (needs {missing})")
        except Exception as exc:                            # noqa: BLE001
            print(f"  {n} failed: {exc}")
    print(f"\nFigures in {FIG_DIR}")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
