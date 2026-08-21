"""
Multimodal freight network: arcs, the road-rail-road state machine and the
sparse matrices the assignment algorithm runs on.

The routing graph is state expanded.  A state is a pair

    (physical node, phase)

with the four phases defined in config.py.  Expanding the graph this way
is what makes the itinerary

    road access -> road_to_rail -> rail -> rail_to_road -> road egress

a hard constraint of the shortest-path problem instead of a rule applied
afterwards.  A transfer is only legal at a BTS TOFC/COFC facility because
those are the only arcs in transfers.csv.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from . import config as C


MODES = ("road", "rail", "water")
MODE_INDEX = {m: i for i, m in enumerate(MODES)}


def normalize_mode(value) -> str:
    text = str(value).strip().lower()
    aliases = {
        "roads": "road", "roadway": "road", "roadways": "road",
        "highway": "road", "highways": "road", "truck": "road",
        "railway": "rail", "railways": "rail", "railroad": "rail",
        "railroads": "rail", "waterway": "water", "waterways": "water",
        "marine": "water", "port": "water",
    }
    return aliases.get(text, text)


@dataclass
class MultimodalNetwork:
    """Directed arcs plus the state-expanded routing structure."""

    # --- physical nodes ---
    node_ids: np.ndarray            # (n_nodes,) str
    node_index: dict                # node_id -> row
    node_xy: np.ndarray             # (n_nodes, 2) EPSG:5070 metres
    node_mode: np.ndarray           # (n_nodes,) mode index

    # --- directed arcs ---
    arc_edge_id: np.ndarray         # (n_arcs,) source edge/transfer id
    arc_u: np.ndarray               # (n_arcs,) tail node row
    arc_v: np.ndarray               # (n_arcs,) head node row
    arc_mode: np.ndarray            # (n_arcs,) mode index
    arc_is_transfer: np.ndarray     # (n_arcs,) bool
    arc_length_km: np.ndarray       # (n_arcs,)
    arc_free_time_hr: np.ndarray    # (n_arcs,)
    arc_money: np.ndarray           # (n_arcs,) $/ton, flow independent
    arc_capacity: np.ndarray        # (n_arcs,) tons/day
    arc_terminal: np.ndarray        # (n_arcs,) terminal id for transfers, else ""

    # --- state-expanded arcs ---
    sarc_from: np.ndarray           # (n_sarcs,) state row
    sarc_to: np.ndarray             # (n_sarcs,) state row
    sarc_arc: np.ndarray            # (n_sarcs,) index into the arc table
    sarc_key: np.ndarray            # (n_sarcs,) sorted from*n_states + to

    n_nodes: int = 0
    n_arcs: int = 0
    n_states: int = 0

    def state(self, node_row, phase) -> np.ndarray:
        return np.asarray(node_row) * C.N_PHASES + phase

    def node_rows(self, ids) -> np.ndarray:
        return np.array([self.node_index[str(i)] for i in ids], dtype=np.int64)

    def lookup_sarc(self, u_state, v_state) -> np.ndarray:
        """Index of the state arc joining two states (vectorised)."""
        key = np.asarray(u_state, dtype=np.int64) * self.n_states + np.asarray(
            v_state, dtype=np.int64
        )
        return np.searchsorted(self.sarc_key, key)

    def build_csr(self, sarc_cost, active=None, reverse=False) -> csr_matrix:
        """
        Sparse matrix for scipy's shortest-path routines.

        active   boolean mask over state arcs; inactive arcs are dropped
                 from the matrix entirely rather than given a large cost,
                 so a disrupted network can never be traversed by paying
                 a penalty.
        reverse  transpose the graph, for searches that start at the
                 destination.
        """
        cost = np.asarray(sarc_cost, dtype=np.float64)
        if active is None:
            u, v, w = self.sarc_from, self.sarc_to, cost
        else:
            m = np.asarray(active, dtype=bool)
            u, v, w = self.sarc_from[m], self.sarc_to[m], cost[m]

        # scipy treats a stored zero as "no edge", so keep costs positive.
        w = np.maximum(w, 1e-9)

        if reverse:
            u, v = v, u

        return csr_matrix((w, (u, v)), shape=(self.n_states, self.n_states))


def _load_nodes():
    nodes = pd.read_csv(C.NODES_FILE)
    nodes["node_id"] = nodes["node_id"].astype(str)
    node_ids = nodes["node_id"].to_numpy()
    index = {nid: i for i, nid in enumerate(node_ids)}
    xy = nodes[["x", "y"]].to_numpy(dtype=np.float64)
    mode = np.array(
        [MODE_INDEX.get(normalize_mode(m), 0) for m in nodes["mode"]],
        dtype=np.int8,
    )
    return node_ids, index, xy, mode


def _physical_arcs(node_index):
    edges = pd.read_csv(
        C.EDGES_FILE,
        usecols=["edge_id", "from_id", "to_id", "mode", "length_m"],
        low_memory=False,
    )
    edges["from_id"] = edges["from_id"].astype(str)
    edges["to_id"] = edges["to_id"].astype(str)
    edges["mode"] = edges["mode"].map(normalize_mode)

    # Self loops carry no freight and would only create zero-cost cycles.
    edges = edges[edges["from_id"] != edges["to_id"]]
    edges = edges[
        edges["from_id"].isin(node_index) & edges["to_id"].isin(node_index)
    ]
    edges = edges.drop_duplicates(["from_id", "to_id", "mode"])

    u = edges["from_id"].map(node_index).to_numpy(np.int64)
    v = edges["to_id"].map(node_index).to_numpy(np.int64)
    mode = edges["mode"].map(MODE_INDEX).fillna(0).to_numpy(np.int8)
    length_km = np.maximum(edges["length_m"].to_numpy(np.float64), 0.0) / 1000.0
    eid = edges["edge_id"].astype(str).to_numpy()

    # The source layer stores each line once; freight moves both ways, so
    # every edge becomes a pair of opposed arcs unless the reverse is
    # already present.
    have = set(zip(u.tolist(), v.tolist(), mode.tolist()))
    need = np.array(
        [(vv, uu, mm) not in have for uu, vv, mm in zip(u, v, mode)],
        dtype=bool,
    )

    arc_u = np.concatenate([u, v[need]])
    arc_v = np.concatenate([v, u[need]])
    arc_mode = np.concatenate([mode, mode[need]])
    arc_len = np.concatenate([length_km, length_km[need]])
    arc_eid = np.concatenate([eid, np.char.add(eid[need], "::rev")])

    return arc_u, arc_v, arc_mode, arc_len, arc_eid


def _transfer_arcs(node_index):
    tr = pd.read_csv(C.TRANSFERS_FILE, low_memory=False)
    tr["from_node"] = tr["from_node"].astype(str)
    tr["to_node"] = tr["to_node"].astype(str)
    tr = tr[
        tr["from_node"].isin(node_index)
        & tr["to_node"].isin(node_index)
        & (tr["from_node"] != tr["to_node"])
    ]
    tr["from_mode"] = tr["from_mode"].map(normalize_mode)
    tr["to_mode"] = tr["to_mode"].map(normalize_mode)

    u = tr["from_node"].map(node_index).to_numpy(np.int64)
    v = tr["to_node"].map(node_index).to_numpy(np.int64)
    tid = tr["transfer_id"].astype(str).to_numpy()
    term = tr["terminal_id"].astype(str).to_numpy()
    direction = (tr["from_mode"] + "_to_" + tr["to_mode"]).to_numpy()

    return u, v, tid, term, direction


def load_network(verbose=True) -> MultimodalNetwork:
    node_ids, node_index, node_xy, node_mode = _load_nodes()
    n_nodes = len(node_ids)

    pu, pv, pmode, plen, peid = _physical_arcs(node_index)
    tu, tv, tid, tterm, tdir = _transfer_arcs(node_index)

    n_phys, n_tr = len(pu), len(tu)

    arc_u = np.concatenate([pu, tu])
    arc_v = np.concatenate([pv, tv])
    arc_mode = np.concatenate([pmode, np.full(n_tr, -1, dtype=np.int8)])
    arc_is_transfer = np.concatenate(
        [np.zeros(n_phys, bool), np.ones(n_tr, bool)]
    )
    arc_length_km = np.concatenate([plen, np.zeros(n_tr)])
    arc_edge_id = np.concatenate([peid, tid])
    arc_terminal = np.concatenate([np.full(n_phys, ""), tterm])

    # --- free-flow time, money cost and capacity ---------------------
    free_time = np.empty(len(arc_u))
    money = np.empty(len(arc_u))
    capacity = np.empty(len(arc_u))

    for m, mi in MODE_INDEX.items():
        sel = (arc_mode == mi) & ~arc_is_transfer
        free_time[sel] = arc_length_km[sel] / C.FREE_FLOW_SPEED_KPH[m]
        money[sel] = arc_length_km[sel] * C.MONEY_COST_PER_TON_KM[m]
        capacity[sel] = C.CAPACITY_TONS_PER_DAY[m]

    free_time[arc_is_transfer] = C.TRANSFER_TIME_HR
    money[arc_is_transfer] = C.TRANSFER_COST_PER_TON
    capacity[arc_is_transfer] = C.TRANSFER_CAPACITY_TONS_PER_DAY

    net = MultimodalNetwork(
        node_ids=node_ids,
        node_index=node_index,
        node_xy=node_xy,
        node_mode=node_mode,
        arc_edge_id=arc_edge_id,
        arc_u=arc_u,
        arc_v=arc_v,
        arc_mode=arc_mode,
        arc_is_transfer=arc_is_transfer,
        arc_length_km=arc_length_km,
        arc_free_time_hr=free_time,
        arc_money=money,
        arc_capacity=capacity,
        arc_terminal=arc_terminal,
        sarc_from=np.empty(0, np.int64),
        sarc_to=np.empty(0, np.int64),
        sarc_arc=np.empty(0, np.int64),
        sarc_key=np.empty(0, np.int64),
        n_nodes=n_nodes,
        n_arcs=len(arc_u),
        n_states=n_nodes * C.N_PHASES,
    )

    _build_state_arcs(net, tdir, n_phys)

    if verbose:
        print(f"  nodes                 {n_nodes:,}")
        print(f"  directed physical arcs{n_phys:>12,}")
        print(f"  directed transfer arcs{n_tr:>12,}")
        print(f"  routing states        {net.n_states:,}")
        print(f"  state arcs            {len(net.sarc_from):,}")

    return net


def _build_state_arcs(net: MultimodalNetwork, transfer_dir, n_phys) -> None:
    """
    Legal phase transitions.

        PRE_RAIL   --road-->        PRE_RAIL
        PRE_RAIL   --road_to_rail-> RAIL_ENTRY
        RAIL_ENTRY --rail-->        ON_RAIL      (at least one real rail arc)
        ON_RAIL    --rail-->        ON_RAIL
        ON_RAIL    --rail_to_road-> POST_RAIL
        POST_RAIL  --road-->        POST_RAIL

    RAIL_ENTRY exists so that a shipment cannot enter a terminal and leave
    it again without ever moving on the rail network.
    """
    road = (net.arc_mode == MODE_INDEX["road"]) & ~net.arc_is_transfer
    rail = (net.arc_mode == MODE_INDEX["rail"]) & ~net.arc_is_transfer

    is_r2r = np.zeros(net.n_arcs, bool)
    is_rail2road = np.zeros(net.n_arcs, bool)
    is_r2r[n_phys:] = transfer_dir == "road_to_rail"
    is_rail2road[n_phys:] = transfer_dir == "rail_to_road"

    transitions = [
        (road, C.PRE_RAIL, C.PRE_RAIL),
        (is_r2r, C.PRE_RAIL, C.RAIL_ENTRY),
        (rail, C.RAIL_ENTRY, C.ON_RAIL),
        (rail, C.ON_RAIL, C.ON_RAIL),
        (is_rail2road, C.ON_RAIL, C.POST_RAIL),
        (road, C.POST_RAIL, C.POST_RAIL),
    ]

    froms, tos, arcs = [], [], []
    for mask, p_from, p_to in transitions:
        idx = np.flatnonzero(mask)
        froms.append(net.arc_u[idx] * C.N_PHASES + p_from)
        tos.append(net.arc_v[idx] * C.N_PHASES + p_to)
        arcs.append(idx)

    sf = np.concatenate(froms)
    st = np.concatenate(tos)
    sa = np.concatenate(arcs)

    # One arc per ordered state pair: a sparse matrix would otherwise sum
    # parallel entries.  Keep the cheapest at free flow.
    key = sf * net.n_states + st
    ff = net.arc_money[sa] + net.arc_free_time_hr[sa]
    order = np.lexsort((ff, key))
    key, sf, st, sa = key[order], sf[order], st[order], sa[order]
    keep = np.ones(len(key), bool)
    keep[1:] = key[1:] != key[:-1]

    net.sarc_from = sf[keep]
    net.sarc_to = st[keep]
    net.sarc_arc = sa[keep]
    net.sarc_key = key[keep]
