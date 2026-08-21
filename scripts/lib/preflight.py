"""
Input checks that run before a stage does any work.

Every script in this pipeline depends on something: a file you download, or
the output of an earlier stage.  Without a check, a missing input surfaces
as a FileNotFoundError traceback two hundred lines into a run, and the path
in that traceback does not tell you whether you forgot a download or forgot
to run 02.

So each script declares what it needs and calls require() first.  If
anything is missing the script says what is missing, says how to get it,
and exits.  Nothing half-finished is written.

    from lib import preflight
    preflight.require(C.OD_FILE, C.BASELINE_DIR / "baseline_od_skim.csv")
"""

from __future__ import annotations

import sys
from pathlib import Path

from . import config as C


# Where each input comes from.
#
# Matched longest-suffix-first against the missing path, so a specific
# file wins over the folder it sits in.

_DOWNLOAD = "download"
_STAGE = "stage"

PROVENANCE = [
    # --- things you download -------------------------------------------
    ("data_raw/counties", _DOWNLOAD,
     "Census county boundaries, cb_2024_us_county_20m",
     "https://www2.census.gov/geo/tiger/GENZ2024/shp/cb_2024_us_county_20m.zip"),
    ("data_raw/faf", _DOWNLOAD,
     "FAF5 regional database, 2018-2024 CSV",
     "https://www.bts.gov/faf  ->  FAF5 Regional Database"),
    ("data_raw/county_factors", _DOWNLOAD,
     "BTS county disaggregation factors (rail origin and destination)",
     "https://www.bts.gov/faf  ->  FAF5 County Disaggregation"),
    ("data_raw/hazard", _DOWNLOAD,
     "NOAA Storm Events detail file for the scenario year",
     "https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/"
     "  ->  StormEvents_details-ftp_v1.0_d2024_*.csv.gz"),
    ("data_raw/hazard/hwm_helene_va.csv", _DOWNLOAD,
     "USGS surveyed high-water marks for Helene (optional, validation only)",
     "https://stn.wim.usgs.gov/fev/#2024Helene"),
    ("data_raw/recovery", _DOWNLOAD,
     "restoration-time tables (these ship with the repository)",
     "if these are missing, re-clone -- they are version controlled"),

    # --- things an earlier stage writes ---------------------------------
    ("data_processed/nodes.csv", _STAGE,
     "the built network", "ships with the repository as nodes.csv.gz"),
    ("data_processed/edges.csv", _STAGE,
     "the built network", "ships with the repository as edges.csv.gz"),
    ("data_processed/transfers.csv", _STAGE,
     "the built network", "ships with the repository as transfers.csv.gz"),
    ("data_raw/hazard/helene_va_flood_events.csv", _STAGE,
     "the storm-event extract for this scenario",
     "python3 scripts/00_extract_hazard.py"),
    ("data_processed/edges_connected.csv", _STAGE,
     "the topology-repaired network",
     "python3 scripts/08_network_connectivity.py --repair"),
    ("data_processed", _STAGE,
     "county-level demand", "python3 scripts/01_build_demand.py"),
    ("outputs/baseline", _STAGE,
     "the baseline assignment", "python3 scripts/02_assign_baseline.py"),
    ("outputs/hazard", _STAGE,
     "flood exposure and restoration times",
     "python3 scripts/03_flood_scenario.py"),
    ("outputs/disruption/severity", _STAGE,
     "the severity sweep", "python3 scripts/06_severity_sweep.py"),
    ("outputs/disruption/criticality", _STAGE,
     "the criticality ranking", "python3 scripts/05_criticality.py"),
    ("outputs/disruption", _STAGE,
     "the disruption losses", "python3 scripts/04_disruption_losses.py"),
]


def _describe(path: Path):
    """Return (kind, what it is, how to get it) for a missing path."""
    text = str(path).replace(str(C.BASE_DIR) + "/", "")
    best = None
    for key, kind, what, how in PROVENANCE:
        if text.startswith(key) and (best is None or len(key) > len(best[0])):
            best = (key, kind, what, how)
    if best is None:
        return (_STAGE, "an input this stage needs", "unknown -- see README.md")
    return best[1:]


def require(*paths, optional=()) -> None:
    """
    Exit cleanly unless every path exists.

    Paths may be files or directories.  A directory counts as present only
    if it contains something, because an empty folder left behind by a
    half-finished run is not an input.
    """
    def present(p):
        p = Path(p)
        if p.is_dir():
            return any(p.iterdir())
        return p.exists()

    missing = [Path(p) for p in paths if not present(p)]
    if not missing:
        return

    rel = lambda p: str(p).replace(str(C.BASE_DIR) + "/", "")
    script = Path(sys.argv[0]).name or "this stage"

    print()
    print("=" * 70)
    print(f"  {script} cannot run yet")
    print("=" * 70)

    downloads = [p for p in missing if _describe(p)[0] == _DOWNLOAD]
    stages = [p for p in missing if _describe(p)[0] == _STAGE]

    if stages:
        print("\n  An earlier stage has not been run:\n")
        seen = set()
        for p in stages:
            kind, what, how = _describe(p)
            print(f"    missing  {rel(p)}")
            if how not in seen:
                seen.add(how)
                print(f"      {what}")
                print(f"      -> {how}\n")

    if downloads:
        print("\n  A data file has not been downloaded:\n")
        for p in downloads:
            kind, what, how = _describe(p)
            print(f"    missing  {rel(p)}")
            print(f"      {what}")
            print(f"      -> {how}\n")

    print("  See the Data section of README.md for the full list.")
    print("=" * 70)
    sys.exit(1)
