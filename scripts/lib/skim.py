"""
Per-OD itinerary statistics at a converged assignment.

The assignment gives arc flows.  Stage 6 needs, for every OD record, the
cost and time actually faced by that shipment so that the baseline and the
disrupted world can be differenced.  This module re-runs the tree searches
once, at the equilibrium *average* costs, and records for each OD pair

    generalized cost   $ per ton
    travel time        hours
    road / rail km
    number of transfers
    itinerary          rail, truck or unserved

Only these summaries are kept.  Writing out the node sequence for every OD
record is what produced a 24 GB file in the earlier feasibility run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra

from . import config as C
from .guelat import average_cost
from .network import MODE_INDEX, MultimodalNetwork


def _accumulate(net, pred, targets, forward, attrs):
    """
    Walk back from every target and sum arc attributes along its path.

    attrs is a dict name -> per-arc array.  Returns dict name -> per-target
    total, plus the number of arcs on each path.
    """
    n = len(targets)
    out = {k: np.zeros(n) for k in attrs}
    hops = np.zeros(n)

    cur = np.asarray(targets, dtype=np.int64)
    alive = np.arange(n, dtype=np.int64)

    while cur.size:
        p = pred[cur]
        ok = p >= 0
        if not ok.any():
            break
        cur, p, alive = cur[ok], p[ok], alive[ok]
        sidx = net.lookup_sarc(p, cur) if forward else net.lookup_sarc(cur, p)
        a = net.sarc_arc[sidx]
        for k, arr in attrs.items():
            out[k] += np.bincount(alive, weights=arr[a], minlength=n)
        hops += np.bincount(alive, minlength=n)
        cur = p

    out["hops"] = hops
    return out


def skim(
    net: MultimodalNetwork,
    demands: list,
    arc_flow_total: np.ndarray,
    active=None,
    allow_truck_only=False,
    verbose=True,
) -> pd.DataFrame:
    """One row per OD record with its equilibrium itinerary."""
    from .guelat import arc_time

    t_eq = arc_time(net, arc_flow_total)
    is_road = (net.arc_mode == MODE_INDEX["road"]) & ~net.arc_is_transfer
    is_rail = (net.arc_mode == MODE_INDEX["rail"]) & ~net.arc_is_transfer

    rows = []

    for d in demands:
        cost_arc = average_cost(net, arc_flow_total, d.vot)
        attrs = {
            "money_usd_per_ton": net.arc_money,
            "time_hr": t_eq,
            "road_km": np.where(is_road, net.arc_length_km, 0.0),
            "rail_km": np.where(is_rail, net.arc_length_km, 0.0),
            "transfers": net.arc_is_transfer.astype(float),
        }
        sc = cost_arc[net.sarc_arc]
        csr_fwd = net.build_csr(sc, active=active, reverse=False)
        csr_rev = net.build_csr(sc, active=active, reverse=True)

        # ---------------- outbound ----------------------------------
        for i, o in enumerate(d.out_sources):
            tgt = d.out_targets[i]
            if tgt.size == 0:
                continue
            s0 = int(o) * C.N_PHASES + C.PRE_RAIL
            dist, pred = dijkstra(
                csr_fwd, indices=s0, return_predecessors=True
            )
            rail_state = tgt * C.N_PHASES + C.POST_RAIL
            cost = dist[rail_state]
            chosen = rail_state
            mode_kind = np.where(np.isfinite(cost), "rail", "unserved")

            if allow_truck_only:
                road_state = tgt * C.N_PHASES + C.PRE_RAIL
                road_cost = dist[road_state] + C.MODE_SHIFT_PENALTY_PER_TON
                take = road_cost < cost
                chosen = np.where(take, road_state, chosen)
                cost = np.where(take, road_cost, cost)
                mode_kind = np.where(
                    take & np.isfinite(road_cost), "truck", mode_kind
                )

            acc = _accumulate(net, pred, chosen, True, attrs)
            rows.append(
                _pack(d, i, "outbound", cost, mode_kind, acc, allow_truck_only)
            )

        # ---------------- inbound -----------------------------------
        for i, dn in enumerate(d.in_sources):
            src = d.in_targets[i]
            if src.size == 0:
                continue
            origin_state = src * C.N_PHASES + C.PRE_RAIL

            s0 = int(dn) * C.N_PHASES + C.POST_RAIL
            dist, pred = dijkstra(
                csr_rev, indices=s0, return_predecessors=True
            )
            cost = dist[origin_state]
            mode_kind = np.where(np.isfinite(cost), "rail", "unserved")
            acc = _accumulate(net, pred, origin_state, False, attrs)

            if allow_truck_only:
                s0r = int(dn) * C.N_PHASES + C.PRE_RAIL
                dist_r, pred_r = dijkstra(
                    csr_rev, indices=s0r, return_predecessors=True
                )
                road_cost = (
                    dist_r[origin_state] + C.MODE_SHIFT_PENALTY_PER_TON
                )
                take = road_cost < cost
                if take.any():
                    acc_r = _accumulate(
                        net, pred_r, origin_state, False, attrs
                    )
                    for k in acc:
                        acc[k] = np.where(take, acc_r[k], acc[k])
                    mode_kind = np.where(
                        take & np.isfinite(road_cost), "truck", mode_kind
                    )
                    cost = np.where(take, road_cost, cost)

            rows.append(
                _pack(d, i, "inbound", cost, mode_kind, acc, allow_truck_only)
            )

        if verbose:
            print(f"  skimmed {d.product}")

    return pd.concat(rows, ignore_index=True)


def _pack(d, i, direction, cost, mode_kind, acc, allow_truck_only):
    if direction == "outbound":
        od_ids, tons = d.out_rows[i], d.out_tons[i]
    else:
        od_ids, tons = d.in_rows[i], d.in_tons[i]

    served = np.isfinite(cost)
    return pd.DataFrame(
        {
            "od_id": od_ids,
            "commodity_group": d.product,
            "direction": direction,
            "tons_daily": tons,
            "itinerary": np.where(served, mode_kind, "unserved"),
            "generalized_cost_usd_per_ton": np.where(served, cost, np.nan),
            "money_usd_per_ton": np.where(
                served, acc["money_usd_per_ton"], np.nan
            ),
            "travel_time_hr": np.where(served, acc["time_hr"], np.nan),
            "road_km": np.where(served, acc["road_km"], np.nan),
            "rail_km": np.where(served, acc["rail_km"], np.nan),
            "transfer_count": np.where(served, acc["transfers"], np.nan),
            "arc_count": np.where(served, acc["hops"], np.nan),
            "vot_usd_per_ton_hr": d.vot,
        }
    )
