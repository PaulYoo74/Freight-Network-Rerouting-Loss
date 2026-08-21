"""
Fetch the public source data the pipeline needs.

Four of the five sources have stable, unauthenticated URLs and are
downloaded here.  The fifth -- the BTS county disaggregation factors --
sits behind bot protection that returns 403 to any scripted request, so it
has to be fetched by hand; this script says exactly what to click.

    python3 scripts/download_data.py            # get whatever is missing
    python3 scripts/download_data.py --force    # re-fetch even if present
    python3 scripts/download_data.py --list     # show status, download nothing

Nothing is re-downloaded if it is already on disk, so this is safe to run
repeatedly and safe to interrupt.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import config as C


UA = "Mozilla/5.0 (compatible; ASSIP-freight-model/1.0; +research use)"
TIMEOUT = 120

CENSUS_URL = (
    "https://www2.census.gov/geo/tiger/GENZ2024/shp/"
    "cb_2024_us_county_20m.zip"
)
FAF_URL = (
    "https://faf.ornl.gov/faf5/data/download_files/"
    "FAF5.7.1_2018-2024.zip"
)
NOAA_DIR_URL = (
    "https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/"
)
USGS_URL = (
    "https://stn.wim.usgs.gov/STNServices/HWMs/FilteredHWMs.json"
    f"?Event={C.USGS_STN_EVENT_ID}&States=VA&EventType=2&EventStatus=0"
)

# The one that cannot be automated.
BTS_PAGE = "https://www.bts.gov/faf/county"


CURL = shutil.which("curl")


def _open(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    return urllib.request.urlopen(req, timeout=TIMEOUT)


def _get_curl(url, dest: Path) -> None:
    """
    Stream to a file with curl.

    Python's urllib is refused at the TLS handshake by faf.ornl.gov --
    every user-agent gets 'Connection reset by peer', while curl to the
    same URL returns 206 immediately.  curl is therefore the primary
    transport wherever it exists, with urllib as the fallback.
    """
    # curl's progress bar is redrawn with carriage returns, which is fine
    # on a terminal and 38 KB of line noise when the output is a pipe --
    # and main.py always pipes.  Show it only when someone is watching.
    live = sys.stdout.isatty()
    cmd = [CURL, "-fL", "--retry", "3", "--retry-delay", "2",
           "--connect-timeout", "30", "-A", UA,
           "--progress-bar" if live else "-s", "-o", str(dest), url]
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise urllib.error.URLError(f"curl exited {proc.returncode}")
    if not live and dest.exists():
        print(f"    {dest.stat().st_size/1e6:.1f} MB")


def _get_urllib(url, dest: Path) -> None:
    with _open(url) as r, open(dest, "wb") as fh:
        total = int(r.headers.get("Content-Length") or 0)
        read = 0
        while chunk := r.read(1 << 20):
            fh.write(chunk)
            read += len(chunk)
            if total:
                print(f"\r    {read/1e6:7.1f} / {total/1e6:.1f} MB  "
                      f"{100*read/total:5.1f}%", end="", flush=True)
            else:
                print(f"\r    {read/1e6:7.1f} MB", end="", flush=True)
    print()


def _fetch(url, dest: Path) -> None:
    """Download url to dest, curl first, urllib as backup."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for name, fn in (("curl", _get_curl), ("urllib", _get_urllib)):
        if name == "curl" and not CURL:
            continue
        try:
            fn(url, dest)
            if dest.exists() and dest.stat().st_size > 0:
                return
            errors.append(f"{name}: empty file")
        except Exception as exc:                       # noqa: BLE001
            errors.append(f"{name}: {exc}")
            print(f"    {name} failed ({exc}); trying the next transport")
    raise urllib.error.URLError("; ".join(errors))


def _get(url, label) -> bytes:
    """Download to memory, via a temporary file."""
    print(f"  fetching {label}")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "download"
        _fetch(url, tmp)
        return tmp.read_bytes()


def _unzip(data: bytes, dest: Path, pattern: str = "") -> list:
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in z.namelist():
            if name.endswith("/"):
                continue
            if pattern and not re.search(pattern, name, re.I):
                continue
            target = dest / Path(name).name
            with z.open(name) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            out.append(target)
    return out


# one function per source; each returns True if the data is now on disk

def have_counties() -> bool:
    return C.COUNTY_SHP.exists()


def get_counties() -> bool:
    files = _unzip(_get(CENSUS_URL, "Census county boundaries (0.9 MB)"),
                   C.DATA_RAW / "counties")
    print(f"    {len(files)} shapefile parts -> data_raw/counties/")
    return have_counties()


def have_faf() -> bool:
    return any((C.DATA_RAW / "faf").glob("FAF5*.csv"))


def get_faf() -> bool:
    print("  FAF5 is 192 MB compressed, 663 MB unzipped -- this is the slow one")
    dest = C.DATA_RAW / "faf"
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        zpath = Path(td) / "faf5.zip"
        print("  fetching FAF5 regional database")
        _fetch(FAF_URL, zpath)
        with zipfile.ZipFile(zpath) as z:
            names = [n for n in z.namelist() if n.lower().endswith(".csv")]
            if not names:
                print(f"    no CSV inside the zip; it holds {z.namelist()[:5]}")
                return False
            for n in names:
                target = dest / Path(n).name
                with z.open(n) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
                print(f"    {target.name}  {target.stat().st_size/1e6:.0f} MB")
    return have_faf()


def have_noaa() -> bool:
    return any((C.DATA_RAW / "hazard").glob(
        f"StormEvents_details-*_d{C.NOAA_STORM_EVENTS_YEAR}_*.csv*"))


def get_noaa() -> bool:
    """NOAA revises these files, so discover the current name rather than
    hard-coding a revision date that will rot."""
    print(f"  listing {NOAA_DIR_URL}")
    listing = _get(NOAA_DIR_URL, "directory listing").decode("utf-8", "replace")
    names = sorted(set(re.findall(
        rf"StormEvents_details-ftp_v1\.0_d{C.NOAA_STORM_EVENTS_YEAR}"
        r"_c\d+\.csv\.gz", listing)))
    if not names:
        print(f"    no {C.NOAA_STORM_EVENTS_YEAR} detail file in the listing")
        return False
    name = names[-1]                      # highest revision date
    print(f"    latest revision: {name}")
    dest = C.DATA_RAW / "hazard"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / name).write_bytes(_get(NOAA_DIR_URL + name, name))
    return have_noaa()


def have_usgs() -> bool:
    return (C.HAZARD_DIR / "hwm_helene_va.csv").exists()


def get_usgs() -> bool:
    """Optional: the independent high-water marks 09_validation.py checks
    the hazard model against."""
    import pandas as pd
    raw = _get(USGS_URL, "USGS surveyed high-water marks")
    recs = json.loads(raw)
    dest = C.HAZARD_DIR
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "hwm_helene_va.json").write_bytes(raw)
    pd.json_normalize(recs).to_csv(dest / "hwm_helene_va.csv", index=False)
    print(f"    {len(recs)} high-water marks -> hwm_helene_va.csv")
    return have_usgs()


def have_factors() -> bool:
    d = C.DATA_RAW / "county_factors"
    return ((d / "rail_origin_factors.csv").exists()
            and (d / "rail_destination_factors.csv").exists())


SOURCES = [
    ("Census county boundaries", have_counties, get_counties, True),
    ("NOAA Storm Events",        have_noaa,     get_noaa,     True),
    ("FAF5 regional database",   have_faf,      get_faf,      True),
    ("USGS high-water marks",    have_usgs,     get_usgs,     False),
    ("BTS county factors",       have_factors,  None,         True),
]


FACTOR_SPEC = {
    "rail_origin_factors.csv": {
        "columns": ["dms_orig", "dms_orig_cnty", "sctgG5", "f_orig"],
        "rows": 10_592,
    },
    "rail_destination_factors.csv": {
        "columns": ["dms_dest", "dms_dest_cnty", "sctgG5", "f_dest"],
        "rows": 11_860,
    },
}

SCTG_GROUPS = ["sctg0109", "sctg1014", "sctg1519", "sctg2033", "sctg3499"]


def check_factors() -> bool:
    """
    Confirm the hand-placed factor files are the right ones.

    A wrong file here is silent and expensive: the model would run and
    produce plausible nonsense.  So the shape is checked rather than
    trusted -- column names, and that each FAF zone's county factors sum
    to 1 within a commodity, which is what makes them disaggregation
    factors at all.
    """
    import pandas as pd
    d = C.DATA_RAW / "county_factors"
    ok = True
    for name, spec in FACTOR_SPEC.items():
        f = d / name
        if not f.exists():
            print(f"    missing  {name}")
            ok = False
            continue
        try:
            t = pd.read_csv(f)
        except Exception as exc:                        # noqa: BLE001
            print(f"    {name}: cannot be read ({exc})")
            ok = False
            continue

        if list(t.columns) != spec["columns"]:
            print(f"    {name}: columns are {list(t.columns)}")
            print(f"      expected {spec['columns']}")
            print(f"      if the BTS file uses other names, rename the "
                  f"columns to these four")
            ok = False
            continue

        zone, county, sctg, fac = spec["columns"]
        bad_groups = sorted(set(t[sctg].unique()) - set(SCTG_GROUPS))
        if bad_groups:
            print(f"    {name}: unexpected commodity codes {bad_groups[:4]}")
            ok = False

        sums = t.groupby([zone, sctg])[fac].sum().round(4)
        share = float(sums.eq(1.0).mean())
        status = "ok" if share > 0.99 else "WRONG"
        print(f"    {name}: {len(t):,} rows "
              f"(expected about {spec['rows']:,}), "
              f"factors sum to 1 in {share:.1%} of zone-commodity groups "
              f"-- {status}")
        if share <= 0.99:
            print(f"      these do not look like disaggregation factors; "
                  f"check you took the rail file, not another mode")
            ok = False
    return ok


def manual_instructions() -> None:
    print()
    print("=" * 70)
    print("  ONE SOURCE MUST BE DOWNLOADED BY HAND")
    print("=" * 70)
    print(f"""
  bts.gov returns 403 to every automated request -- curl, Python and a
  spoofed browser user-agent were all refused, so this cannot be
  scripted.  In an actual browser it is about a minute.

  1. Open   {BTS_PAGE}
     (documentation: {BTS_PAGE}/documentation)

  2. In the download section, take the county disaggregation factors for
     ALL counties -- BTS describes it as "disaggregation factors for all
     counties".  Do not take a single-state file; the model needs the
     national set, because Virginia freight originates everywhere.

  3. Unzip it.  The archive holds factor files split by mode and by
     direction.  You need the two RAIL ones, origin and destination.

  4. Put them in data_raw/county_factors/ named exactly:

         rail_origin_factors.csv
         rail_destination_factors.csv

     They must have these columns, in this order:

         rail_origin_factors.csv       dms_orig, dms_orig_cnty, sctgG5, f_orig
         rail_destination_factors.csv  dms_dest, dms_dest_cnty, sctgG5, f_dest

     If the BTS column names differ, rename them to these.  As a sanity
     check the files should be roughly 10,600 and 11,900 rows, cover about
     130 FAF zones and 2,570 counties, and the factors must sum to 1.0
     within each (zone, commodity) pair.

  5. Run this script again.  It will check the files and say whether they
     are right before anything else uses them.
""")
    print("=" * 70)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true",
                    help="re-download even if the file is already present")
    ap.add_argument("--list", action="store_true",
                    help="report what is present and exit")
    args = ap.parse_args()

    print("=" * 70)
    print("SOURCE DATA")
    print("=" * 70)

    if args.list:
        for name, have, _, required in SOURCES:
            tag = "required" if required else "optional"
            print(f"  {'present' if have() else 'MISSING':<8} {tag:<9} {name}")
        return 0

    missing_required = []
    for name, have, get, required in SOURCES:
        if have() and not args.force:
            print(f"\n  {name}: already present, skipping")
            continue
        if get is None:
            missing_required.append(name)
            continue
        print(f"\n  {name}")
        try:
            if not get():
                print(f"    download finished but the file is not where "
                      f"expected")
                if required:
                    missing_required.append(name)
        except (urllib.error.URLError, urllib.error.HTTPError,
                zipfile.BadZipFile, TimeoutError) as exc:
            print(f"    FAILED: {exc}")
            if required:
                missing_required.append(name)

    print()
    print("=" * 70)
    for name, have, _, required in SOURCES:
        tag = "required" if required else "optional"
        print(f"  {'present' if have() else 'MISSING':<8} {tag:<9} {name}")
    print("=" * 70)

    if have_factors():
        print("\n  checking the hand-placed BTS factor files")
        if not check_factors():
            print("\n  The BTS factor files are present but do not look "
                  "right.")
            manual_instructions()
            return 1
    else:
        manual_instructions()

    still = [n for n, have, _, req in SOURCES if req and not have()]
    if still:
        print(f"\n  Still missing: {', '.join(still)}")
        return 1
    print("\n  Everything the pipeline needs is on disk.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
