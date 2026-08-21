"""
Guelat, Florian & Crainic (1990) multimode multiproduct assignment.

    "A Multimode Multiproduct Network Assignment Model for Strategic
     Planning of Freight Flows", Transportation Science 24(1), 25-39.

Flows are per product p on arc a

    v_a^p          total arc flow  v_a = sum_p v_a^p

and the cost of an arc depends on the flow already on it, so products
compete for the same infrastructure.  The model minimises total system
cost

    F(v) = sum_a sum_p  v_a^p * c_a^p(v_a)

which is solved by the Gauss-Seidel-Linear Approximation algorithm: cycle
through the products one at a time, and for the product currently being
considered take one linear-approximation (Frank-Wolfe) step -- a
multimodal shortest-path loading on the *marginal* costs, followed by an
exact line search.  Convergence is measured by the relative gap.

This is what makes the assignment different from the all-or-nothing
loading in scripts/legacy/02_baseline.py, which was only a feasibility check.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse.csgraph import dijkstra

from . import config as C
from .network import MODE_INDEX, MultimodalNetwork


@dataclass
class ProductDemand:
    """One commodity group's OD table, grouped for tree searches."""

    product: str
    vot: float                               # $ per ton-hour

    # outbound: searches run forward from a Virginia origin
    out_sources: np.ndarray                  # (n_o,) node rows
    out_targets: list                        # n_o arrays of node rows
    out_tons: list                           # n_o arrays of tons/day
    out_rows: list                           # n_o arrays of OD row ids

    # inbound: searches run backward from a Virginia destination
    in_sources: np.ndarray                   # (n_d,) node rows
    in_targets: list
    in_tons: list
    in_rows: list

    total_tons: float = 0.0


@dataclass
class AssignmentResult:
    arc_flow_by_product: dict = field(default_factory=dict)   # p -> (n_arcs,)
    arc_flow_total: np.ndarray = None
    iterations: int = 0
    relative_gap: float = np.inf
    objective: float = 0.0
    gap_history: list = field(default_factory=list)
    unreachable_tons: dict = field(default_factory=dict)


def congestion_ratio(net: MultimodalNetwork, total_flow) -> np.ndarray:
    """x_a / K_a including the background load from non-modelled traffic."""
    background = C.BACKGROUND_UTILISATION * net.arc_capacity
    return (np.asarray(total_flow) + background) / np.maximum(net.arc_capacity, 1e-9)


def arc_time(net: MultimodalNetwork, total_flow) -> np.ndarray:
    """BPR travel time, hours per ton of freight moved over the arc."""
    r = congestion_ratio(net, total_flow)
    return net.arc_free_time_hr * (1.0 + C.BPR_ALPHA * r ** C.BPR_BETA)


def arc_time_derivative(net: MultimodalNetwork, total_flow) -> np.ndarray:
    """dt_a/dv_a."""
    r = congestion_ratio(net, total_flow)
    return (
        net.arc_free_time_hr
        * C.BPR_ALPHA
        * C.BPR_BETA
        * r ** (C.BPR_BETA - 1.0)
        / np.maximum(net.arc_capacity, 1e-9)
    )


def average_cost(net, total_flow, vot) -> np.ndarray:
    """c_a^p(v): what a ton of product p actually pays on arc a."""
    return net.arc_money + vot * arc_time(net, total_flow)


def marginal_cost(net, total_flow, vot_weighted_flow, vot) -> np.ndarray:
    """
    dF/dv_a^p = c_a^p(v_a) + sum_q v_a^q * dc_a^q/dv_a

    The second term is what a extra ton of p imposes on every other
    product already using the arc.  vot_weighted_flow is sum_q VOT_q v_a^q.
    """
    return (
        net.arc_money
        + vot * arc_time(net, total_flow)
        + vot_weighted_flow * arc_time_derivative(net, total_flow)
    )


def objective(net, flow_by_product, vots) -> float:
    """F(v) in dollars per day."""
    total = sum(flow_by_product.values())
    t = arc_time(net, total)
    money_part = float(np.dot(net.arc_money, total))
    time_part = 0.0
    for p, f in flow_by_product.items():
        time_part += vots[p] * float(np.dot(t, f))
    return money_part + time_part


def _trace_flows(net, pred, targets, tons, forward, sarc_flow):
    """
    Walk the shortest-path tree back from every target at once and add the
    demand onto each state arc it uses.

    Storing paths for every OD record is what made the earlier baseline
    produce a 24 GB file; only arc totals are kept here.
    """
    cur = np.asarray(targets, dtype=np.int64)
    flow = np.asarray(tons, dtype=np.float64)

    idx_chunks, w_chunks = [], []
    while cur.size:
        p = pred[cur]
        ok = p >= 0
        if not ok.any():
            break
        cur, flow, p = cur[ok], flow[ok], p[ok]
        sidx = net.lookup_sarc(p, cur) if forward else net.lookup_sarc(cur, p)
        idx_chunks.append(sidx)
        w_chunks.append(flow)
        cur = p

    if idx_chunks:
        sarc_flow += np.bincount(
            np.concatenate(idx_chunks),
            weights=np.concatenate(w_chunks),
            minlength=len(net.sarc_from),
        )


def all_or_nothing(
    net: MultimodalNetwork,
    demand: ProductDemand,
    sarc_cost: np.ndarray,
    active: np.ndarray | None,
    allow_truck_only: bool,
):
    """
    Load the product onto least-cost itineraries.

    Returns the resulting arc flows, the total cost of the loading
    (sum of demand times shortest-path cost, the lower bound used in the
    relative gap) and the tonnage that has no feasible itinerary.
    """
    n_sarcs = len(net.sarc_from)
    sarc_flow = np.zeros(n_sarcs)
    lower_bound = 0.0
    penalty_total = 0.0
    unreachable = 0.0

    csr_fwd = net.build_csr(sarc_cost, active=active, reverse=False)
    csr_rev = net.build_csr(sarc_cost, active=active, reverse=True)

    # ---------------- outbound: Virginia origin -> anywhere ----------
    for i, o in enumerate(demand.out_sources):
        tgt_nodes = demand.out_targets[i]
        tons = demand.out_tons[i]
        if tons.size == 0:
            continue

        s0 = int(o) * C.N_PHASES + C.PRE_RAIL
        dist, pred = dijkstra(
            csr_fwd, indices=s0, return_predecessors=True, min_only=False
        )

        rail_state = tgt_nodes * C.N_PHASES + C.POST_RAIL
        cost = dist[rail_state]
        chosen = rail_state

        if allow_truck_only:
            # One forward search already gives the truck-only itinerary:
            # a PRE_RAIL state can only be entered by a road arc, so the
            # distance to (destination, PRE_RAIL) is the all-road cost.
            road_state = tgt_nodes * C.N_PHASES + C.PRE_RAIL
            road_cost = dist[road_state] + C.MODE_SHIFT_PENALTY_PER_TON
            take_road = road_cost < cost
            chosen = np.where(take_road, road_state, chosen)
            cost = np.where(take_road, road_cost, cost)

        ok = np.isfinite(cost)
        unreachable += float(tons[~ok].sum())
        if not ok.any():
            continue
        if allow_truck_only:
            penalty_total += float(
                tons[ok & take_road].sum() * C.MODE_SHIFT_PENALTY_PER_TON
            )
        lower_bound += float(np.dot(cost[ok], tons[ok]))
        _trace_flows(net, pred, chosen[ok], tons[ok], True, sarc_flow)

    # ---------------- inbound: anywhere -> Virginia destination ------
    for i, d in enumerate(demand.in_sources):
        src_nodes = demand.in_targets[i]
        tons = demand.in_tons[i]
        if tons.size == 0:
            continue

        s0 = int(d) * C.N_PHASES + C.POST_RAIL
        dist, pred = dijkstra(
            csr_rev, indices=s0, return_predecessors=True, min_only=False
        )
        origin_state = src_nodes * C.N_PHASES + C.PRE_RAIL
        cost = dist[origin_state]

        if allow_truck_only:
            s0r = int(d) * C.N_PHASES + C.PRE_RAIL
            dist_r, pred_r = dijkstra(
                csr_rev, indices=s0r, return_predecessors=True, min_only=False
            )
            road_cost = dist_r[origin_state] + C.MODE_SHIFT_PENALTY_PER_TON
            take_road = road_cost < cost

            ok_road = take_road & np.isfinite(road_cost)
            if ok_road.any():
                penalty_total += float(
                    tons[ok_road].sum() * C.MODE_SHIFT_PENALTY_PER_TON
                )
                lower_bound += float(
                    np.dot(road_cost[ok_road], tons[ok_road])
                )
                _trace_flows(
                    net, pred_r, origin_state[ok_road], tons[ok_road],
                    False, sarc_flow,
                )
            keep = ~take_road
        else:
            keep = np.ones(len(cost), bool)

        ok = keep & np.isfinite(cost)
        unreachable += float(tons[keep & ~np.isfinite(cost)].sum())
        if ok.any():
            lower_bound += float(np.dot(cost[ok], tons[ok]))
            _trace_flows(
                net, pred, origin_state[ok], tons[ok], False, sarc_flow
            )

    arc_flow = np.bincount(
        net.sarc_arc, weights=sarc_flow, minlength=net.n_arcs
    )
    return arc_flow, lower_bound, unreachable, penalty_total


def _line_search(net, flow_by_product, product, direction, vots):
    """
    Exact minimisation of F along v^p + lambda * direction, lambda in [0,1].

    F is convex in lambda, so a golden-section search converges quickly and
    needs no derivatives.
    """
    others_total = sum(
        f for p, f in flow_by_product.items() if p != product
    )
    others_vot = sum(
        vots[p] * f for p, f in flow_by_product.items() if p != product
    )
    base = flow_by_product[product]
    vot_p = vots[product]

    def F(lam):
        fp = base + lam * direction
        total = others_total + fp
        t = arc_time(net, total)
        return float(
            np.dot(net.arc_money, total)
            + np.dot(t, others_vot + vot_p * fp)
        )

    a, b = 0.0, 1.0
    gr = (np.sqrt(5.0) - 1.0) / 2.0
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd = F(c), F(d)
    for _ in range(C.GUELAT_LINE_SEARCH_STEPS):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = F(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = F(d)
        if b - a < 1e-4:
            break
    return 0.5 * (a + b)


def assign(
    net: MultimodalNetwork,
    demands: list,
    active=None,
    allow_truck_only=False,
    warm_start=None,
    max_iterations=None,
    gap_tol=None,
    verbose=True,
    label="",
):
    """
    Run the Gauss-Seidel-Linear Approximation algorithm to convergence.

    active           boolean mask over state arcs; False removes the arc
                     from the network (a flooded link or a closed terminal)
    allow_truck_only accept an all-road itinerary for rail demand, at the
                     mode-shift penalty.  Off for the baseline, on under
                     disruption
    warm_start       arc flows by product from a previous solution
    """
    vots = {d.product: d.vot for d in demands}
    max_iter = max_iterations or C.GUELAT_MAX_ITERATIONS
    tol = gap_tol or C.GUELAT_RELATIVE_GAP_TOL

    # ---- initial feasible solution ----------------------------------
    #
    # A warm start is only usable when it is feasible for THIS network.
    # Seeding a disrupted solve with the intact-network flows would leave
    # freight sitting on flooded arcs: the linear-approximation step moves
    # v <- (1-lambda) v + lambda y, so with lambda < 1 the flow on a closed
    # arc never reaches zero and the "disrupted" solution keeps routing
    # trains over washed-out track.  So the warm start is dropped whenever
    # arcs have been removed.
    if warm_start is not None and active is not None:
        closed_arcs = np.ones(net.n_arcs, bool)
        closed_arcs[net.sarc_arc[np.asarray(active, bool)]] = False
        on_closed = sum(
            float(np.asarray(f)[closed_arcs].sum()) for f in warm_start.values()
        )
        if on_closed > 1e-9:
            if verbose:
                print(
                    f"  {label + ' ' if label else ''}warm start carries "
                    f"{on_closed:,.1f} tons/day on arcs that are now closed; "
                    "starting cold instead"
                )
            warm_start = None

    if warm_start is not None:
        flow = {p: np.array(f, dtype=np.float64) for p, f in warm_start.items()}
        for d in demands:
            flow.setdefault(d.product, np.zeros(net.n_arcs))
    else:
        flow = {d.product: np.zeros(net.n_arcs) for d in demands}
        for d in demands:
            sc = average_cost(net, np.zeros(net.n_arcs), d.vot)[net.sarc_arc]
            f, _, _, _ = all_or_nothing(net, d, sc, active, allow_truck_only)
            flow[d.product] = f

    result = AssignmentResult(arc_flow_by_product=flow)
    header = f"[{label}] " if label else ""

    for it in range(1, max_iter + 1):
        upper = 0.0     # sum_a sum_p v_a^p * marginal cost
        lower = 0.0     # sum_p sum_od demand * shortest marginal path
        unreachable = {}

        # ---- Gauss-Seidel: one product at a time --------------------
        for d in demands:
            p = d.product
            total = sum(flow.values())
            vot_weighted = sum(vots[q] * f for q, f in flow.items())

            mc = marginal_cost(net, total, vot_weighted, d.vot)
            target, lb, un, pen = all_or_nothing(
                net, d, mc[net.sarc_arc], active, allow_truck_only
            )
            unreachable[p] = un

            upper += float(np.dot(mc, flow[p]))
            # The mode-shift penalty is an itinerary-level cost with no
            # arc to sit on, so it appears in the shortest-path lower
            # bound but cannot appear in the arc-based upper bound.
            # Removing it keeps the two sides of the gap comparable.
            lower += lb - pen

            direction = target - flow[p]
            lam = _line_search(net, flow, p, direction, vots)
            flow[p] = flow[p] + lam * direction

        gap = abs(upper - lower) / max(abs(upper), 1e-9)
        obj = objective(net, flow, vots)
        result.gap_history.append(gap)

        if verbose:
            print(
                f"  {header}iter {it:2d}  relative gap {gap:.3e}   "
                f"F = ${obj:,.0f}/day"
            )

        result.iterations = it
        result.relative_gap = gap
        result.objective = obj
        result.unreachable_tons = unreachable

        if gap < tol:
            if verbose:
                print(f"  {header}converged")
            break

    result.arc_flow_by_product = flow
    result.arc_flow_total = sum(flow.values())
    return result
