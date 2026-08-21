"""
Turn a RITIS export into the road recovery table the model reads.

RITIS is roadway-oriented and has no rail operational history, so it is
used for road recovery only; rail and terminals keep their literature
restoration distributions.

Two export shapes are handled.

EVENT EXPORT (RITIS Event Query Tool -> Excel/CSV)
    needs a closure start and a reopen/clear timestamp per event.
    recovery = reopen - closure_start

PROBE SPEED EXPORT (Probe Data Analytics / NPMRDS, 15-minute bins)
    needs segment id, timestamp, observed speed and a reference speed.
    Follows the VDOT "regain time" definition: the interval from the start
    of the incident until observed speed returns to within 5 mph of the
    segment's normal baseline.  This is the better measure because it
    captures the queue that persists after the road physically reopens.

Usage
    python3 scripts/ingest_ritis.py --events  path/to/export.csv
    python3 scripts/ingest_ritis.py --speeds  path/to/export.csv

Writes data_raw/recovery/ritis_road_recovery.csv, which lib/recovery.py
picks up automatically in place of the placeholder defaults.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import config as C

OUT = C.RECOVERY_DIR / "ritis_road_recovery.csv"

# Observed recovery durations are ranked and split at these quantiles to
# give the four damage states the model uses.  Change here if you have a
# depth-based classification for the road segments instead.
DAMAGE_QUANTILES = {
    "minor": (0.00, 0.35),
    "moderate": (0.35, 0.70),
    "extensive": (0.70, 0.90),
    "complete": (0.90, 1.00),
}

SPEED_RECOVERED_MPH = 5.0     # VDOT: within 5 mph of the baseline


def pick(columns, *candidates):
    low = {str(c).strip().lower(): c for c in columns}
    for cand in candidates:
        if cand in low:
            return low[cand]
    for cand in candidates:
        for k, orig in low.items():
            if cand in k:
                return orig
    return None


def read_any(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path, low_memory=False)


def durations_from_events(path: Path) -> pd.Series:
    df = read_any(path)
    start_col = pick(
        df.columns, "closure start", "start time", "starttime", "begin",
        "open time", "start",
    )
    end_col = pick(
        df.columns, "reopen", "closed time", "clear time", "end time",
        "endtime", "end",
    )
    if start_col is None or end_col is None:
        raise SystemExit(
            "Could not find start/end columns.\n"
            f"Columns present: {list(df.columns)}"
        )
    print(f"  start column  {start_col}")
    print(f"  end column    {end_col}")

    t0 = pd.to_datetime(df[start_col], errors="coerce")
    t1 = pd.to_datetime(df[end_col], errors="coerce")
    days = (t1 - t0).dt.total_seconds() / 86400.0
    return days[(days > 0) & days.notna()]


def durations_from_speeds(path: Path) -> pd.Series:
    df = read_any(path)
    seg = pick(df.columns, "tmc", "segment", "segment_id", "link")
    ts = pick(df.columns, "measurement_tstamp", "timestamp", "time", "date")
    spd = pick(df.columns, "speed")
    ref = pick(df.columns, "reference_speed", "historical_average_speed",
               "average_speed", "free_flow", "baseline")
    if None in (seg, ts, spd, ref):
        raise SystemExit(
            "Need segment, timestamp, speed and a reference speed column.\n"
            f"Columns present: {list(df.columns)}"
        )
    print(f"  segment {seg} | time {ts} | speed {spd} | baseline {ref}")

    df = df[[seg, ts, spd, ref]].copy()
    df.columns = ["seg", "ts", "speed", "ref"]
    df["ts"] = pd.to_datetime(df["ts"], errors="coerce")
    df = df.dropna().sort_values(["seg", "ts"])

    out = []
    for s, g in df.groupby("seg"):
        degraded = g["speed"] < (g["ref"] - SPEED_RECOVERED_MPH)
        if not degraded.any():
            continue
        start = g.loc[degraded, "ts"].iloc[0]
        after = g[(g["ts"] > start) & ~degraded]
        if after.empty:
            continue
        out.append((after["ts"].iloc[0] - start).total_seconds() / 86400.0)

    return pd.Series([d for d in out if d > 0], dtype=float)


def build_table(days: pd.Series, source: str) -> pd.DataFrame:
    if len(days) < 20:
        print(
            f"\nWARNING: only {len(days)} observations. The quantile split "
            "into four damage states will be noisy; consider widening the "
            "query window or the geography."
        )

    rows = [
        {
            "asset_class": "road_link", "damage_state": "none",
            "idle_days_mean": 0.0, "repair_days_mean": 0.0,
            "total_days_mean": 0.0, "total_days_sd": 0.0,
            "source": source,
        }
    ]
    for state, (q0, q1) in DAMAGE_QUANTILES.items():
        lo, hi = days.quantile(q0), days.quantile(q1)
        band = days[(days >= lo) & (days <= hi)]
        if band.empty:
            band = days
        rows.append(
            {
                "asset_class": "road_link",
                "damage_state": state,
                "idle_days_mean": round(float(band.mean()) * 0.15, 4),
                "repair_days_mean": round(float(band.mean()) * 0.85, 4),
                "total_days_mean": round(float(band.mean()), 4),
                "total_days_sd": round(float(band.std(ddof=0) or 0.0), 4),
                "source": (
                    f"{source}; n={len(band)}, "
                    f"quantile band {q0:.2f}-{q1:.2f}"
                ),
            }
        )
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--events", type=Path, help="RITIS Event Query export")
    g.add_argument("--speeds", type=Path, help="RITIS probe speed export")
    args = ap.parse_args()

    if args.events:
        print(f"Reading RITIS event export: {args.events}")
        days = durations_from_events(args.events)
        source = f"RITIS Event Query export ({args.events.name}), closure duration"
    else:
        print(f"Reading RITIS probe speed export: {args.speeds}")
        days = durations_from_speeds(args.speeds)
        source = (
            f"RITIS probe speeds ({args.speeds.name}), VDOT regain time, "
            f"recovered within {SPEED_RECOVERED_MPH:.0f} mph of baseline"
        )

    print(f"\n{len(days):,} usable recovery observations")
    if len(days):
        print(
            f"  median {days.median():.2f} d   mean {days.mean():.2f} d   "
            f"p90 {days.quantile(0.9):.2f} d   max {days.max():.2f} d"
        )

    table = build_table(days, source)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False)
    print(f"\nWritten {OUT}")
    print(table[["damage_state", "total_days_mean", "total_days_sd"]]
          .to_string(index=False))
    print(
        "\nRe-run scripts/03_flood_scenario.py and "
        "scripts/04_disruption_losses.py to use these values."
    )


if __name__ == "__main__":
    main()
