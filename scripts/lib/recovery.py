"""
Stage 5 -- flood depth to damage state to recovery time to availability.

The whole point of this module is that the assignment downstream never
needs to know where a recovery time came from:

    ROAD      RITIS observed reopening   -----+
    RAIL      restoration literature     -----+---> T_i ---> A_i(t) ---> Guelat
    TERMINAL  restoration literature     -----+

Road recovery is meant to be empirical.  RITIS is roadway-oriented and has
no rail operational history, so rail and terminals use published
restoration distributions instead.  If data_raw/recovery/ritis_road_recovery.csv
exists it replaces the road placeholder automatically.

Availability follows the rule agreed for this model: an arc is usable only
when both of its end nodes and its own interior have recovered,

    A_e(t) = A_u(t) * A_v(t) * A_e_local(t)

which is implemented as T_e = max(T_u, T_v, max over hazard points on e).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


RITIS_FILE = C.RECOVERY_DIR / "ritis_road_recovery.csv"
ROAD_DEFAULT_FILE = C.RECOVERY_DIR / "road_restoration_defaults.csv"
RAIL_FILE = C.RECOVERY_DIR / "rail_restoration.csv"
TERMINAL_FILE = C.RECOVERY_DIR / "terminal_restoration.csv"


def damage_state(depth_m) -> np.ndarray:
    """
    Inundation depth (metres) -> damage state.

    Thresholds live in config.FLOOD_DEPTH_THRESHOLDS_M so the whole
    fragility assumption can be moved in one place for sensitivity tests.
    """
    d = np.asarray(depth_m, dtype=float)
    t = C.FLOOD_DEPTH_THRESHOLDS_M
    out = np.full(d.shape, "complete", dtype=object)
    out[d < t["extensive"]] = "extensive"
    out[d < t["moderate"]] = "moderate"
    out[d < t["minor"]] = "minor"
    out[d < t["none"]] = "none"
    return out


def load_restoration_tables(verbose=True) -> tuple[dict, dict]:
    """
    Returns (mean_days, sd_days), each keyed by (asset_class, damage_state).
    """
    frames = []

    if RITIS_FILE.exists():
        road = pd.read_csv(RITIS_FILE)
        road_source = f"RITIS ({RITIS_FILE.name})"
    else:
        road = pd.read_csv(ROAD_DEFAULT_FILE)
        road_source = f"placeholder defaults ({ROAD_DEFAULT_FILE.name})"
    frames.append(road)
    frames.append(pd.read_csv(RAIL_FILE))
    frames.append(pd.read_csv(TERMINAL_FILE))

    table = pd.concat(frames, ignore_index=True)
    mean = {
        (r.asset_class, r.damage_state): float(r.total_days_mean)
        for r in table.itertuples()
    }
    sd = {
        (r.asset_class, r.damage_state): float(r.total_days_sd)
        for r in table.itertuples()
    }

    if verbose:
        print(f"  road recovery source   {road_source}")
        print(f"  rail recovery source   {RAIL_FILE.name} (literature)")
        print(f"  terminal recovery      {TERMINAL_FILE.name} (literature)")
        if not RITIS_FILE.exists():
            print(
                "  NOTE: road recovery times are placeholders. Drop "
                f"{RITIS_FILE.name} into data_raw/recovery/ and re-run to "
                "replace them with the empirical RITIS distribution."
            )

    return mean, sd


def recovery_days(asset_class, states, mean_table) -> np.ndarray:
    """Mean restoration time in days for each asset."""
    ac = np.asarray(asset_class, dtype=object)
    st = np.asarray(states, dtype=object)
    return np.array(
        [mean_table.get((a, s), 0.0) for a, s in zip(ac, st)], dtype=float
    )


def ritis_available() -> bool:
    return RITIS_FILE.exists()


def classify_rail_asset(length_km, crosses_water) -> np.ndarray:
    """
    Rail arcs are split into embankment and bridge because their
    restoration times differ by an order of magnitude.  The network layer
    carries no bridge attribute, so a rail arc is treated as bridge-like
    when it crosses mapped surface water.
    """
    cw = np.asarray(crosses_water, dtype=bool)
    return np.where(cw, "rail_bridge", "rail_embankment")


def arc_recovery_from_points(
    n_arcs: int,
    point_arc: np.ndarray,
    point_days: np.ndarray,
    endpoint_days_u: np.ndarray,
    endpoint_days_v: np.ndarray,
) -> np.ndarray:
    """
    T_e = max(T_u, T_v, max over the hazard points sampled along e).

    An arc is only reopened once its slowest component is back, which is
    the rule agreed for this model: a long link cannot be declared open
    just because its two distant end nodes happen to be dry.
    """
    interior = np.zeros(n_arcs)
    if len(point_arc):
        np.maximum.at(interior, point_arc, point_days)
    return np.maximum(interior, np.maximum(endpoint_days_u, endpoint_days_v))


def availability_at(day: float, recovery_days_per_arc: np.ndarray) -> np.ndarray:
    """A_e(t): True once the arc has recovered."""
    return np.asarray(day) >= np.asarray(recovery_days_per_arc)


def distinct_network_states(recovery_days_per_arc, analysis_days) -> list:
    """
    The network only changes when something reopens, so the disrupted
    assignment is run once per distinct availability pattern rather than
    once per day.  Returns [(day, n_closed_arcs)] for the days that
    actually differ.
    """
    seen = {}
    order = []
    for day in analysis_days:
        closed = int((~availability_at(day, recovery_days_per_arc)).sum())
        if closed not in seen:
            seen[closed] = day
            order.append((day, closed))
    return order
