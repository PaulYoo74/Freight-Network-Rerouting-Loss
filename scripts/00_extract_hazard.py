"""
Cut the storm-event extract for the scenario out of the NOAA yearly file.

NOAA publishes one Storm Events detail file per year, covering the whole
country and every event type.  This stage narrows it to the scenario the
model runs: one state, flooding only, one date window.  Those three
settings live in lib/config.py, so pointing the model at a different flood
is a matter of editing SCENARIO_START, SCENARIO_END and
NOAA_STORM_EVENTS_YEAR rather than hand-filtering a spreadsheet.

    input   data_raw/hazard/StormEvents_details-ftp_v1.0_d<YEAR>_*.csv.gz
    output  data_raw/hazard/helene_va_flood_events.csv

For Hurricane Helene this selects 116 county-level flood and flash-flood
records out of the 69,801 in the 2024 file.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import config as C
from lib import preflight


OUT = C.HAZARD_DIR / "helene_va_flood_events.csv"


def find_yearly_file() -> Path:
    """The NOAA detail file for the scenario year, however it was named."""
    hits = sorted(C.HAZARD_DIR.glob(
        f"StormEvents_details-*_d{C.NOAA_STORM_EVENTS_YEAR}_*.csv*"))
    if not hits:
        print()
        print("=" * 70)
        print("  00_extract_hazard.py cannot run yet")
        print("=" * 70)
        print("\n  A data file has not been downloaded:\n")
        print(f"    missing  data_raw/hazard/StormEvents_details-ftp_v1.0_"
              f"d{C.NOAA_STORM_EVENTS_YEAR}_*.csv.gz")
        print("      NOAA Storm Events detail file for the scenario year")
        print("      -> https://www.ncei.noaa.gov/pub/data/swdi/stormevents/"
              "csvfiles/\n")
        print("  See the Data section of README.md for the full list.")
        print("=" * 70)
        raise SystemExit(1)
    return hits[-1]          # the most recently revised version


def main() -> None:
    preflight.require(C.HAZARD_DIR)

    src = find_yearly_file()
    print("=" * 70)
    print(f"STAGE 0  --  STORM-EVENT EXTRACT: {C.SCENARIO_LABEL}")
    print("=" * 70)
    print(f"\nReading {src.name}")

    ev = pd.read_csv(src, low_memory=False)
    print(f"  {len(ev):,} records, nationwide, all event types")

    begin = pd.to_datetime(ev["BEGIN_DATE_TIME"],
                           format="%d-%b-%y %H:%M:%S", errors="coerce")

    keep = (
        (ev["STATE_FIPS"].astype("Int64") == int(C.FOCUS_STATE_FIPS))
        & ev["EVENT_TYPE"].isin(C.FLOOD_EVENT_TYPES)
        & (begin >= C.SCENARIO_START)
        & (begin < C.SCENARIO_END)
    )
    sel = ev[keep].copy()

    print(f"\nFilter")
    print(f"  state FIPS       {C.FOCUS_STATE_FIPS}")
    print(f"  event types      {', '.join(C.FLOOD_EVENT_TYPES)}")
    print(f"  begins in        [{C.SCENARIO_START}, {C.SCENARIO_END})")
    print(f"\n  {len(sel):,} records kept, "
          f"{sel['CZ_NAME'].nunique()} counties")

    if sel.empty:
        print("\n  Nothing matched.  Check SCENARIO_START, SCENARIO_END and "
              "NOAA_STORM_EVENTS_YEAR in lib/config.py.")
        raise SystemExit(1)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    sel.to_csv(OUT, index=False)
    print(f"\nWritten {OUT.relative_to(C.BASE_DIR)}")
    print("\nNext: python3 scripts/03_flood_scenario.py")


if __name__ == "__main__":
    main()
