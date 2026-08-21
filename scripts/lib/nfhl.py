"""
FEMA National Flood Hazard Layer lookup.

Asks the NFHL map service which flood zone each hazard point falls in.
The query sends the points themselves as a multipoint geometry, so the
service returns only the polygons that actually contain a network asset
instead of every floodplain polygon in the study area.

Layer 28 of the public NFHL MapServer is S_FLD_HAZ_AR, the flood hazard
zones.

Three things about the service that have to be handled:

  * NFHL polygons carry enormous vertex counts.  An unsimplified response
    for four points is about 5 MB, which is why an untuned query is
    unusably slow.  The server is asked to generalise the geometry to 20 m
    first, well below the 500 m hazard-point spacing, which cuts the
    payload by two orders of magnitude;
  * beyond a size that depends on how much geometry the points touch, the
    service refuses the query with an "Unable to complete operation" body
    returned inside a normal 200 response.  That has to be detected
    explicitly -- otherwise every point in the batch silently comes back
    as "not in a floodplain" and the scenario reports no damage at all;
  * response size depends on how spread out the points are, so points are
    sorted cell-major before batching and any batch that still fails is
    split and retried.

Missing lookups are treated as fatal rather than as "not flooded", so a
partial failure can never quietly understate the damage.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
from shapely.geometry import Point, shape
from shapely.strtree import STRtree

NFHL_QUERY = (
    "https://hazards.fema.gov/arcgis/rest/services/public/NFHL/"
    "MapServer/28/query"
)

SFHA_ZONES = {"A", "AE", "AH", "AO", "AR", "A99", "V", "VE", "V1-30", "A1-30"}

# NFHL polygons carry enormous vertex counts: an unsimplified response for
# four points is about 5 MB, which is why large multipoint queries time out
# or come back as a bare HTTP 400.  Asking the server to generalise the
# geometry first cuts that by two orders of magnitude and lets the batch
# size go up.  20 m is far below the 500 m hazard-point spacing, so it
# costs nothing in accuracy.
MAX_ALLOWABLE_OFFSET_DEG = 0.0002        # ~20 m
GEOMETRY_PRECISION = 6

MAX_POINTS_PER_QUERY = 250

# Points are grouped into ~20 km cells before batching so each request
# covers a compact area.  Sorting by latitude alone is not enough:
# consecutive points then sit hundreds of kilometres apart in longitude.
GRID_CELL_DEG = 0.2

# Modest concurrency: the service is public and shared.
N_WORKERS = 4


class NFHLError(RuntimeError):
    pass


def classify_zone(fld_zone, zone_subty) -> str:
    """NFHL attributes -> the depth classes used by config.FLOOD_ZONE_DEPTH_M."""
    z = str(fld_zone or "").strip().upper()
    sub = str(zone_subty or "").strip().upper()
    if z in SFHA_ZONES:
        return "SFHA"
    if z == "X" and "0.2 PCT" in sub:
        return "X500"
    return "NONE"


def _request(pts, timeout=120):
    params = {
        "geometry": json.dumps(
            {"points": pts, "spatialReference": {"wkid": 4326}}
        ),
        "geometryType": "esriGeometryMultipoint",
        "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "where": "1=1",
        "outFields": "FLD_ZONE,ZONE_SUBTY",
        "returnGeometry": "true",
        "outSR": "4326",
        "f": "geojson",
        "maxAllowableOffset": str(MAX_ALLOWABLE_OFFSET_DEG),
        "geometryPrecision": str(GEOMETRY_PRECISION),
    }
    req = urllib.request.Request(
        NFHL_QUERY,
        data=urllib.parse.urlencode(params).encode(),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as fh:
        payload = json.load(fh)

    # The service reports failure inside a 200 response.
    if isinstance(payload, dict) and "error" in payload:
        raise NFHLError(str(payload["error"].get("message", payload["error"])))
    if "features" not in payload:
        raise NFHLError(f"unexpected response keys {list(payload)[:6]}")
    return payload.get("features") or []


def _fetch(pts, retries=3):
    """Fetch one batch, splitting it if the service refuses the size."""
    last = None
    for attempt in range(retries):
        try:
            return _request(pts)
        except NFHLError as exc:
            last = exc
            if len(pts) > 1:
                mid = len(pts) // 2
                return _fetch(pts[:mid], retries) + _fetch(pts[mid:], retries)
            time.sleep(1.0 * (attempt + 1))
        except Exception as exc:                            # noqa: BLE001
            last = exc
            time.sleep(2.0 * (attempt + 1))
    raise NFHLError(f"batch of {len(pts)} failed: {last}")


def query_zones(lon, lat, batch=MAX_POINTS_PER_QUERY, verbose=True,
                retries=3) -> pd.DataFrame:
    """
    Flood zone for each (lon, lat) in WGS84.

    Returns zone_class ("SFHA" / "X500" / "NONE"), the raw NFHL attributes,
    and is_floodway, which flags points sitting in the regulatory floodway.
    The floodway is the stream channel itself, so it is the proxy for "this
    rail arc crosses water and behaves like a bridge, not an embankment".
    """
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    n = len(lon)

    zone = np.full(n, "NONE", dtype=object)
    raw_zone = np.full(n, "", dtype=object)
    raw_sub = np.full(n, "", dtype=object)
    floodway = np.zeros(n, dtype=bool)
    if n == 0:
        return pd.DataFrame(
            {"zone_class": zone, "fld_zone": raw_zone,
             "zone_subty": raw_sub, "is_floodway": floodway}
        )

    # Sort cell-major so each batch stays inside one ~20 km cell.
    cx = np.floor(lon / GRID_CELL_DEG).astype(np.int64)
    cy = np.floor(lat / GRID_CELL_DEG).astype(np.int64)
    key = np.lexsort((lon, lat, cx, cy))

    n_batches = (n + batch - 1) // batch
    failures = 0
    t0 = time.time()
    done_points = 0

    def work(b):
        idx = key[b * batch:(b + 1) * batch]
        pts = [[float(lon[i]), float(lat[i])] for i in idx]
        return b, idx, _fetch(pts, retries=retries)

    with ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
        futures = [pool.submit(work, b) for b in range(n_batches)
                   if key[b * batch:(b + 1) * batch].size]
        for k_done, fut in enumerate(as_completed(futures), start=1):
            try:
                b, idx, feats = fut.result()
            except Exception as exc:                        # noqa: BLE001
                failures += 1
                print(f"    NFHL batch FAILED: {exc}")
                continue

            _assign(feats, idx, lon, lat, zone, raw_zone, raw_sub, floodway)
            done_points += len(idx)

            if verbose and (k_done % 5 == 0 or k_done == len(futures)):
                rate = done_points / max(time.time() - t0, 1e-6)
                print(
                    f"    NFHL {done_points:,}/{n:,} points  "
                    f"{int((zone != 'NONE').sum()):,} in a floodplain  "
                    f"eta {(n - done_points) / max(rate, 1e-6) / 60:,.1f} min"
                )

    if failures:
        raise NFHLError(
            f"{failures} of {n_batches} NFHL batches failed. Refusing to "
            "continue: missing lookups would silently be read as "
            "'not flooded' and understate the damage."
        )

    return pd.DataFrame(
        {
            "zone_class": zone,
            "fld_zone": raw_zone,
            "zone_subty": raw_sub,
            "is_floodway": floodway,
        }
    )


def _assign(feats, idx, lon, lat, zone, raw_zone, raw_sub, floodway):
    """Point-in-polygon for one batch's response."""
    polys, props = [], []
    for f in feats:
        try:
            polys.append(shape(f["geometry"]))
            props.append(f.get("properties", {}) or {})
        except Exception:                                   # noqa: BLE001
            continue
    if not polys:
        return

    tree = STRtree(polys)
    for i in idx:
        p = Point(lon[i], lat[i])
        best = "NONE"
        for j in tree.query(p):
            if not polys[j].intersects(p):
                continue
            pr = props[j]
            cls = classify_zone(pr.get("FLD_ZONE"), pr.get("ZONE_SUBTY"))
            if "FLOODWAY" in str(pr.get("ZONE_SUBTY") or "").upper():
                floodway[i] = True
            # SFHA beats the 0.2% zone beats nothing
            if cls == "SFHA" or (cls == "X500" and best == "NONE"):
                best = cls
                raw_zone[i] = str(pr.get("FLD_ZONE") or "")
                raw_sub[i] = str(pr.get("ZONE_SUBTY") or "")
        zone[i] = best
