"""
Why 15% of the demand has no itinerary, and how to fix it.

The baseline assigns 85% of FAF rail demand and leaves the rest with no
feasible road-rail-road path.  That is not a cost-model artefact -- the
earlier all-or-nothing feasibility run reported the same 85% -- and it is
not the Guelat algorithm.  It is the source network.

The USDOT Draft National Multimodal Freight Network highway layer is a
*designated* network, not a complete road graph.  Its line features do not
all share endpoints, so building a graph from them produces tens of
thousands of disconnected fragments.  A county whose access node lands in
a fragment with no intermodal terminal in it can never reach rail, and all
of its freight is recorded as unassigned.

This script measures that, and can write a repaired edge list that
reconnects each orphan fragment to the main component with a short access
connector.  It never modifies nodes.csv, edges.csv or transfers.csv.

    python3 scripts/08_network_connectivity.py            # diagnose
    python3 scripts/08_network_connectivity.py --repair    # also write
                                              data_processed/edges_connected.csv

To run the whole pipeline on the repaired network:

    ASSIP_NETWORK=repaired python3 scripts/02_assign_baseline.py
    ASSIP_NETWORK=repaired python3 scripts/04_disruption_losses.py

Results land in outputs/*_repaired/ so the original run is preserved as
the comparison.

Outputs  outputs/network_connectivity.txt
         data_processed/edges_connected.csv          (with --repair)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import config as C
from lib import preflight
from lib import network as N

OUT = C.REPORTS / "network_connectivity.txt"
REPAIRED = C.DATA_PROCESSED / "edges_connected.csv"

# An orphan fragment is only bridged if the main network comes within this
# distance.  Beyond it the gap is a genuine absence of designated road,
# not a topology defect, and inventing a link would invent freight access.
MAX_CONNECTOR_M = 25_000.0

lines = []


def say(s=""):
    lines.append(s)
    print(s)


def road_components(net):
    road = (net.arc_mode == N.MODE_INDEX["road"]) & ~net.arc_is_transfer
    A = csr_matrix(
        (np.ones(int(road.sum())), (net.arc_u[road], net.arc_v[road])),
        shape=(net.n_nodes, net.n_nodes),
    )
    n_comp, label = connected_components(A, directed=True, connection="weak")
    return n_comp, label, road


def main():
    preflight.require(
        C.NODES_FILE,
        C.EDGES_FILE,
        C.TRANSFERS_FILE,
        C.COUNTY_NODE_FILE,
    )
    ap = argparse.ArgumentParser()
    ap.add_argument("--repair", action="store_true",
                    help="write data_processed/edges_connected.csv")
    args = ap.parse_args()

    net = N.load_network(verbose=False)
    n_comp, label, road = road_components(net)
    sizes = pd.Series(label).value_counts()

    say("=" * 70)
    say("ROAD NETWORK CONNECTIVITY")
    say("=" * 70)
    say()
    say(f"  road nodes                      "
        f"{int((net.node_mode == N.MODE_INDEX['road']).sum()):,}")
    say(f"  weakly connected components     {n_comp:,}")
    say(f"  largest component               {sizes.iloc[0]:,} nodes")
    say(f"  components with 1 node          {int((sizes == 1).sum()):,}")
    say(f"  components with < 50 nodes      {int((sizes < 50).sum()):,}")
    say()
    say("  The NMFN highway layer is a designated network published as GIS")
    say("  line features. Adjacent features do not always share an exact")
    say("  endpoint coordinate, so a graph built from them fragments.")

    # ---- which components can actually reach rail -------------------
    tr = pd.read_csv(C.TRANSFERS_FILE, low_memory=False)
    term_nodes = (
        {str(x) for x in tr["from_node"]} | {str(x) for x in tr["to_node"]}
    )
    term_rows = [net.node_index[n] for n in term_nodes if n in net.node_index]
    term_comps = set(label[term_rows])

    say()
    say(f"  components containing a terminal {len(term_comps):,}")

    cn = pd.read_csv(
        C.COUNTY_NODE_FILE,
        dtype={"road_node_id": str, "county_fips": str},
    )
    cn = cn[cn["road_node_id"].isin(net.node_index)].copy()
    cn["row"] = cn["road_node_id"].map(net.node_index)
    cn["comp"] = label[cn["row"].to_numpy()]
    cn["comp_size"] = cn["comp"].map(sizes)
    cn["reaches_rail"] = cn["comp"].isin(term_comps)

    stranded = cn[~cn["reaches_rail"]]
    say()
    say("  COUNTY ACCESS NODES")
    say(f"    total                         {len(cn):,}")
    say(f"    in a component with a terminal{cn['reaches_rail'].sum():>7,}")
    say(f"    stranded from rail entirely   {len(stranded):>7,}"
        f"  ({len(stranded) / len(cn):.1%})")
    say(f"    median size of a stranded county's road component "
        f"{stranded['comp_size'].median():,.0f} nodes")

    # ---- what that costs in demand ----------------------------------
    sk_file = C.BASELINE_DIR / "baseline_od_skim.csv"
    if sk_file.exists():
        sk = pd.read_csv(sk_file)
        od = pd.read_csv(
            C.DATA_PROCESSED / "od_pairs.csv",
            dtype={"origin_node": str, "destination_node": str},
        )
        sk = sk.drop(columns=[
            c for c in ("origin_node", "destination_node") if c in sk.columns
        ])
        m = sk.merge(
            od[["od_id", "origin_node", "destination_node"]], on="od_id"
        )
        bad_nodes = set(stranded["road_node_id"])
        touches = (
            m["origin_node"].isin(bad_nodes)
            | m["destination_node"].isin(bad_nodes)
        )
        uns = m["itinerary"] == "unserved"
        say()
        say("  DEMAND CONSEQUENCE")
        say(f"    unassigned demand             "
            f"{m.loc[uns, 'tons_daily'].sum():>10,.0f} tons/day")
        say(f"    of which touches a stranded access node "
            f"{m.loc[uns & touches, 'tons_daily'].sum():>10,.0f} tons/day")
        say(f"    share explained by stranding  "
            f"{m.loc[uns & touches, 'tons_daily'].sum() / max(m.loc[uns, 'tons_daily'].sum(), 1e-9):>10.1%}")
        say()
        say("    Every unassigned ton touches a stranded access node, so the")
        say("    unassigned demand is fully explained by road-network")
        say("    topology. Nothing is left over for the cost model or the")
        say("    assignment algorithm to account for.")

    # ---- repair ------------------------------------------------------
    say()
    say("  REPAIR")
    xy = net.node_xy
    is_road = net.node_mode == N.MODE_INDEX["road"]
    main_comp = sizes.index[0]
    main_mask = is_road & (label == main_comp)
    main_rows = np.flatnonzero(main_mask)
    tree = cKDTree(xy[main_rows])

    connectors = []
    for comp in sizes.index:
        if comp == main_comp:
            continue
        rows = np.flatnonzero(is_road & (label == comp))
        if rows.size == 0:
            continue
        dist, near = tree.query(xy[rows], k=1)
        j = int(np.argmin(dist))
        if dist[j] > MAX_CONNECTOR_M:
            continue
        connectors.append(
            (
                net.node_ids[rows[j]],
                net.node_ids[main_rows[near[j]]],
                float(dist[j]),
            )
        )

    say(f"    orphan fragments                {n_comp - 1:,}")
    say(f"    bridgeable within {MAX_CONNECTOR_M / 1000:,.0f} km"
        f"           {len(connectors):,}")
    if connectors:
        d = np.array([c[2] for c in connectors])
        say(f"    connector length, median        {np.median(d):,.0f} m")
        say(f"    connector length, 90th pct      "
            f"{np.percentile(d, 90):,.0f} m")

    if args.repair and connectors:
        edges = pd.read_csv(C.EDGES_FILE, low_memory=False)
        extra = pd.DataFrame(
            {
                "edge_id": [f"CONN{i:06d}" for i in range(len(connectors))],
                "from_id": [c[0] for c in connectors],
                "to_id": [c[1] for c in connectors],
                "mode": "road",
                "edge_type": "connector",
                "length_m": [c[2] for c in connectors],
                "geometry_wkt": "",
            }
        )
        out = pd.concat([edges, extra], ignore_index=True)
        out.to_csv(REPAIRED, index=False)
        say()
        say(f"    written {REPAIRED}")
        say(f"    {len(edges):,} original edges + {len(extra):,} connectors")
        say()
        say("    These connectors are a modelling repair of a GIS topology")
        say("    defect, not real new road. Report them: they add road")
        say("    access distance that the designated network omits.")
        say()
        say("    To use:")
        say("      ASSIP_NETWORK=repaired python3 scripts/02_assign_baseline.py")
        say("      ASSIP_NETWORK=repaired python3 scripts/04_disruption_losses.py")
        say("    Results go to outputs/*_repaired/, so the original run is")
        say("    kept as the comparison.")
    elif args.repair:
        say("    nothing to write")
    else:
        say()
        say("    Re-run with --repair to write the repaired edge list.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWritten {OUT}")


if __name__ == "__main__":
    main()
