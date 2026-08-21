"""
Shared pieces of the disruption accounting.

These live here rather than inside a numbered pipeline script because five
different scripts need them.  Previously each one reached back into
04_disruption_losses.py through importlib, which coupled every caller to
that file's exact name.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def base_edge_ids(net):
    return pd.Series(net.arc_edge_id).str.replace(
        "::rev", "", regex=False
    ).to_numpy()


def closure_mask(net, base_ids, arc_rec, term_rec, day):
    """State-arc mask: False where the arc is still out of service on `day`."""
    closed = set(
        arc_rec.loc[arc_rec["arc_recovery_days"] > day, "edge_id"].astype(str)
    )
    if len(term_rec):
        closed |= set(
            term_rec.loc[
                term_rec["recovery_days"] > day, "transfer_id"
            ].astype(str)
        )
    arc_closed = np.isin(base_ids, list(closed)) if closed else np.zeros(
        net.n_arcs, bool
    )
    return ~arc_closed[net.sarc_arc], arc_closed


def compare(baseline, disrupted, od_meta):
    """
    Per-OD loss components, in dollars per day.

    Only OD records that had a feasible itinerary in the baseline are
    counted.  The rest are a limitation of the network model, not an
    effect of the flood, and including them would inflate every result.
    """
    b = baseline.rename(columns=lambda c: c + "_b" if c != "od_id" else c)
    d = disrupted.rename(columns=lambda c: c + "_d" if c != "od_id" else c)
    m = b.merge(d, on="od_id", how="inner")
    m = m[m["itinerary_b"] != "unserved"].copy()

    q = m["tons_daily_b"].to_numpy()
    vot = m["vot_usd_per_ton_hr_b"].to_numpy()

    # transfer money is carved out of the money term so it is visible
    tr_b = m["transfer_count_b"].to_numpy() * C.TRANSFER_COST_PER_TON
    tr_d = np.nan_to_num(m["transfer_count_d"].to_numpy()) * (
        C.TRANSFER_COST_PER_TON
    )
    money_b = m["money_usd_per_ton_b"].to_numpy()
    money_d = np.nan_to_num(m["money_usd_per_ton_d"].to_numpy())

    served_d = m["itinerary_d"].to_numpy() != "unserved"
    shifted = m["itinerary_d"].to_numpy() == "truck"

    m["tons_daily"] = q
    m["served_disrupted"] = served_d
    m["mode_shifted"] = shifted & served_d

    m["L_linehaul"] = np.where(
        served_d, q * ((money_d - tr_d) - (money_b - tr_b)), 0.0
    )
    m["L_transfer"] = np.where(served_d, q * (tr_d - tr_b), 0.0)
    m["L_delay"] = np.where(
        served_d,
        q * vot * (
            np.nan_to_num(m["travel_time_hr_d"].to_numpy())
            - m["travel_time_hr_b"].to_numpy()
        ),
        0.0,
    )
    m["L_modeshift"] = np.where(
        m["mode_shifted"], q * C.MODE_SHIFT_PENALTY_PER_TON, 0.0
    )
    m["unserved_tons"] = np.where(served_d, 0.0, q)

    m = m.merge(od_meta, on="od_id", how="left")
    # Freight that cannot move at all: report the exposure it represents
    # and a delay-equivalent floor, never a single "this much was lost".
    m["unserved_value_usd"] = m["unserved_tons"] * m["value_per_ton"].fillna(0)
    m["unserved_delay_floor_usd"] = m["unserved_tons"] * vot * 24.0

    m["L_transport"] = (
        m["L_linehaul"] + m["L_transfer"] + m["L_delay"] + m["L_modeshift"]
    )
    return m


def integrate(daily: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """
    Turn daily loss rates at the breakpoint days into totals over the
    horizon.  Each solved day holds until the next one.
    """
    days = sorted(daily["day"].unique())
    spans = {}
    for i, d0 in enumerate(days):
        d1 = days[i + 1] if i + 1 < len(days) else horizon
        spans[d0] = max(d1 - d0, 0)

    out = daily.copy()
    out["span_days"] = out["day"].map(spans)
    value_cols = [c for c in out.columns if c.startswith(("L_", "unserved_"))]
    for c in value_cols:
        out[c + "_total"] = out[c] * out["span_days"]
    return out
