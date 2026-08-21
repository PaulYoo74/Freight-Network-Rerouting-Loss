"""
Stage 5 -- Hurricane Helene flood scenario, exposure, damage and recovery.

    NOAA Storm Events   ->  which counties flooded, and how hard
    FEMA NFHL           ->  which assets sit in a mapped floodplain
    USGS high-water marks -> observed local intensity
                                |
                                v
                          flood depth at each hazard point
                                |
                                v
                          damage state  ->  restoration time
                                |
                                v
                          T_e for every arc, T for every terminal

Hazard points are sampled along the real line geometry of each edge, not
between its end nodes, so a flood affects the piece of track it actually
crosses.  They are not added to the routing graph; the graph only sees the
resulting arc recovery time.

Outputs  outputs/hazard/
             helene_footprint_counties.csv
             helene_hazard_points.csv
             helene_arc_recovery.csv
             helene_terminal_recovery.csv
             helene_exposure_summary.txt
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import wkt
from shapely.geometry import LineString, MultiLineString

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import config as C
from lib import preflight
from lib import network as N
from lib import nfhl
from lib import recovery as R

HAZARD_POINT_SPACING_M = 500.0
CACHE = C.HAZARD_OUT / "nfhl_cache.csv"


def build_footprint():
    """Counties with an NWS flood or flash-flood event during Helene."""
    src = C.HAZARD_DIR / "helene_va_flood_events.csv"
    ev = pd.read_csv(src, low_memory=False)
    ev["fips"] = "51" + ev["CZ_FIPS"].astype(int).astype(str).str.zfill(3)

    def dmg(s):
        if pd.isna(s):
            return 0.0
        s = str(s).strip()
        if not s or s == "0":
            return 0.0
        mult = {"K": 1e3, "M": 1e6, "B": 1e9}
        return float(s[:-1]) * mult[s[-1]] if s[-1] in mult else float(s)

    ev["damage_usd"] = ev["DAMAGE_PROPERTY"].map(dmg) + ev[
        "DAMAGE_CROPS"
    ].map(dmg)

    by_county = ev.groupby("fips").agg(
        n_events=("EVENT_ID", "size"),
        damage_usd=("damage_usd", "sum"),
        county=("CZ_NAME", "first"),
    ).reset_index()

    counties = gpd.read_file(C.COUNTY_SHP).to_crs(C.PROJECT_CRS)
    counties["fips"] = (
        counties["STATEFP"].str.zfill(2) + counties["COUNTYFP"].str.zfill(3)
    )
    foot = counties[counties["fips"].isin(by_county["fips"])].merge(
        by_county, on="fips", how="left"
    )

    # ---- observed local intensity from USGS high-water marks --------
    hwm_file = C.HAZARD_DIR / "hwm_helene_va.csv"
    if hwm_file.exists():
        hwm = pd.read_csv(hwm_file, low_memory=False)
        hwm["depth_m"] = (
            pd.to_numeric(hwm["height_above_gnd"], errors="coerce") * 0.3048
        )
        hwm = hwm.dropna(
            subset=["depth_m", "latitude", "longitude"]
        ).reset_index(drop=True)
        pts = gpd.GeoDataFrame(
            hwm,
            geometry=gpd.points_from_xy(hwm["longitude"], hwm["latitude"]),
            crs="EPSG:4326",
        ).to_crs(C.PROJECT_CRS)
        joined = gpd.sjoin(
            pts, foot[["geometry", "fips"]], predicate="within"
        )
        hwm_depth = joined.groupby("fips")["depth_m"].mean()
        hwm_n = joined.groupby("fips")["depth_m"].size()
    else:
        hwm_depth, hwm_n = pd.Series(dtype=float), pd.Series(dtype=int)

    foot["hwm_mean_depth_m"] = foot["fips"].map(hwm_depth)
    foot["hwm_count"] = foot["fips"].map(hwm_n).fillna(0).astype(int)

    # ---- county intensity multiplier --------------------------------
    #
    # A dimensionless multiplier centred on 1.0 for the typical flooded
    # county, built from the evidence that exists: how many flood events
    # NWS logged, how much damage they caused, and, where the USGS
    # surveyed it, how deep the water actually was.
    def z(series):
        s = pd.to_numeric(series, errors="coerce")
        if s.notna().sum() < 2 or s.std(ddof=0) == 0:
            return pd.Series(0.0, index=series.index)
        return ((s - s.mean()) / s.std(ddof=0)).fillna(0.0)

    score = (
        z(foot["n_events"])
        + z(np.log1p(foot["damage_usd"]))
        + 2.0 * z(foot["hwm_mean_depth_m"])
    ) / 4.0
    foot["intensity"] = np.clip(1.0 + 0.5 * score, 0.40, 2.00)

    return foot


def sample_edges(foot, verbose=True):
    """
    Sample points every HAZARD_POINT_SPACING_M along the real geometry of
    every edge that touches the footprint.
    """
    foot_union = foot.geometry.union_all()
    minx, miny, maxx, maxy = foot_union.bounds

    rows = []
    kept_geom = {}
    scanned = 0

    for chunk in pd.read_csv(
        C.EDGES_FILE,
        usecols=["edge_id", "from_id", "to_id", "mode", "length_m",
                 "geometry_wkt"],
        chunksize=50_000,
        low_memory=False,
    ):
        scanned += len(chunk)
        chunk = chunk[chunk["from_id"] != chunk["to_id"]]

        for r in chunk.itertuples(index=False):
            try:
                geom = wkt.loads(r.geometry_wkt)
            except Exception:                              # noqa: BLE001
                continue
            gx0, gy0, gx1, gy1 = geom.bounds
            if gx1 < minx or gx0 > maxx or gy1 < miny or gy0 > maxy:
                continue
            if not geom.intersects(foot_union):
                continue

            clipped = geom.intersection(foot_union)
            if clipped.is_empty:
                continue

            lines = []
            if isinstance(clipped, LineString):
                lines = [clipped]
            elif isinstance(clipped, MultiLineString):
                lines = list(clipped.geoms)
            else:
                lines = [g for g in getattr(clipped, "geoms", [])
                         if isinstance(g, LineString)]

            kept_geom[r.edge_id] = geom
            for line in lines:
                L = line.length
                n_pts = max(2, int(L // HAZARD_POINT_SPACING_M) + 1)
                for d in np.linspace(0, L, n_pts):
                    p = line.interpolate(d)
                    rows.append(
                        (r.edge_id, r.from_id, r.to_id, r.mode, p.x, p.y)
                    )

        if verbose and scanned % 200_000 == 0:
            print(f"    scanned {scanned:,} edges, {len(rows):,} points")

    pts = pd.DataFrame(
        rows,
        columns=["edge_id", "from_id", "to_id", "mode", "x", "y"],
    )
    return pts, kept_geom


def main():
    preflight.require(
        C.EDGES_FILE,
        C.NODES_FILE,
        C.COUNTY_SHP,
        C.HAZARD_DIR / "helene_va_flood_events.csv",
        C.RECOVERY_DIR,
    )
    start = time.time()
    C.HAZARD_OUT.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"STAGE 5  --  FLOOD SCENARIO: {C.SCENARIO_LABEL}")
    print("=" * 70)

    print("\n1. Footprint from NOAA Storm Events")
    foot = build_footprint()
    print(f"   counties flooded      {len(foot)}")
    print(f"   footprint area        {foot.area.sum() / 1e6:,.0f} km2")
    print(f"   NWS flood events      {int(foot['n_events'].sum()):,}")
    print(f"   reported damage       ${foot['damage_usd'].sum():,.0f}")
    print(
        f"   counties with USGS high-water marks  "
        f"{int((foot['hwm_count'] > 0).sum())}"
        f"  ({int(foot['hwm_count'].sum())} marks)"
    )
    foot.drop(columns="geometry").to_csv(
        C.HAZARD_OUT / "helene_footprint_counties.csv", index=False
    )

    print("\n2. Hazard points along the real edge geometry")
    pts, _ = sample_edges(foot)
    print(f"   edges intersecting footprint  {pts['edge_id'].nunique():,}")
    print(f"   hazard points ({HAZARD_POINT_SPACING_M:.0f} m spacing)  "
          f"{len(pts):,}")

    # county of each hazard point -> intensity
    gpts = gpd.GeoDataFrame(
        pts, geometry=gpd.points_from_xy(pts["x"], pts["y"]),
        crs=C.PROJECT_CRS,
    )
    gpts = gpd.sjoin(
        gpts, foot[["geometry", "fips", "intensity", "county"]],
        predicate="within", how="left",
    ).drop(columns="index_right")
    gpts["intensity"] = gpts["intensity"].fillna(1.0)

    print("\n3. FEMA NFHL flood zone at each hazard point")
    if CACHE.exists():
        zones = pd.read_csv(CACHE)
        if len(zones) == len(gpts):
            print(f"   using cached lookup ({CACHE.name})")
        else:
            zones = None
    else:
        zones = None

    if zones is None:
        ll = gpts.to_crs("EPSG:4326")
        zones = nfhl.query_zones(
            ll.geometry.x.to_numpy(), ll.geometry.y.to_numpy()
        )
        zones.to_csv(CACHE, index=False)

    for col in zones.columns:
        gpts[col] = zones[col].to_numpy()

    in_plain = gpts["zone_class"] != "NONE"
    print(f"   points in a mapped floodplain  {int(in_plain.sum()):,}"
          f" / {len(gpts):,}")
    print(gpts["zone_class"].value_counts().to_string())

    print("\n4. Depth, damage state and restoration time")
    mean_days, _ = R.load_restoration_tables()

    severity = C.SEVERITY_LEVELS[C.DEFAULT_SEVERITY]
    base_depth = gpts["zone_class"].map(C.FLOOD_ZONE_DEPTH_M).fillna(0.0)
    gpts["depth_m"] = base_depth * gpts["intensity"] * severity
    gpts["damage_state"] = R.damage_state(gpts["depth_m"].to_numpy())

    gpts["asset_class"] = np.select(
        [gpts["mode"] == "rail", gpts["mode"] == "road"],
        [
            R.classify_rail_asset(None, gpts["is_floodway"].to_numpy()),
            "road_link",
        ],
        default="water_link",
    )
    gpts["recovery_days"] = R.recovery_days(
        gpts["asset_class"], gpts["damage_state"], mean_days
    )

    keep = [
        "edge_id", "from_id", "to_id", "mode", "x", "y", "fips", "county",
        "intensity", "zone_class", "fld_zone", "is_floodway", "depth_m",
        "asset_class", "damage_state", "recovery_days",
    ]
    gpts[keep].to_csv(C.HAZARD_OUT / "helene_hazard_points.csv", index=False)

    print("   damage states over all hazard points:")
    print(gpts["damage_state"].value_counts().reindex(
        C.DAMAGE_STATES, fill_value=0).to_string())

    # ---- collapse to edges -----------------------------------------
    edge_rec = gpts.groupby("edge_id").agg(
        mode=("mode", "first"),
        from_id=("from_id", "first"),
        to_id=("to_id", "first"),
        max_depth_m=("depth_m", "max"),
        worst_damage=("damage_state", lambda s: max(
            s, key=lambda x: C.DAMAGE_STATES.index(x))),
        asset_class=("asset_class", lambda s: s.mode().iat[0]),
        recovery_days=("recovery_days", "max"),
        n_points=("edge_id", "size"),
    ).reset_index()

    # ---- node recovery, evaluated AT the node ------------------------
    #
    # A node's flood exposure has to be measured at the node's own
    # coordinates.  Taking the worst hazard point anywhere along an
    # incident edge would let one damaged bridge close every other arc
    # that happens to share an endpoint with it, which propagates a
    # 119-day closure across the whole subnetwork.
    print("\n4b. Node exposure, evaluated at each node")
    node_ids = pd.unique(
        pd.concat([gpts["from_id"], gpts["to_id"]]).astype(str)
    )
    all_nodes = pd.read_csv(C.NODES_FILE)
    all_nodes["node_id"] = all_nodes["node_id"].astype(str)
    nsub = all_nodes[all_nodes["node_id"].isin(set(node_ids))].copy()
    gn = gpd.GeoDataFrame(
        nsub, geometry=gpd.points_from_xy(nsub["x"], nsub["y"]),
        crs=C.PROJECT_CRS,
    )
    gn = gpd.sjoin(
        gn, foot[["geometry", "fips", "intensity"]],
        predicate="within", how="left",
    ).drop(columns="index_right")
    gn["intensity"] = gn["intensity"].fillna(1.0)

    ncache = C.HAZARD_OUT / "nfhl_node_cache.csv"
    if ncache.exists() and len(pd.read_csv(ncache)) == len(gn):
        nz = pd.read_csv(ncache)
        print(f"   using cached node lookup ({ncache.name})")
    else:
        lln = gn.to_crs("EPSG:4326")
        nz = nfhl.query_zones(
            lln.geometry.x.to_numpy(), lln.geometry.y.to_numpy()
        )
        nz.to_csv(ncache, index=False)

    gn = gn.reset_index(drop=True)
    for col in nz.columns:
        gn[col] = nz[col].to_numpy()
    gn["depth_m"] = (
        gn["zone_class"].map(C.FLOOD_ZONE_DEPTH_M).fillna(0.0)
        * gn["intensity"] * severity
    )
    gn["damage_state"] = R.damage_state(gn["depth_m"].to_numpy())
    gn["asset_class"] = np.select(
        [gn["mode"] == "rail", gn["mode"] == "road"],
        [
            R.classify_rail_asset(None, gn["is_floodway"].to_numpy()),
            "road_link",
        ],
        default="water_link",
    )
    gn["recovery_days"] = R.recovery_days(
        gn["asset_class"], gn["damage_state"], mean_days
    )
    gn[["node_id", "mode", "zone_class", "depth_m", "damage_state",
        "recovery_days"]].to_csv(
        C.HAZARD_OUT / "helene_node_recovery.csv", index=False
    )
    print(f"   nodes evaluated       {len(gn):,}")
    print(f"   nodes damaged         "
          f"{int((gn['damage_state'] != 'none').sum()):,}")

    node_days = dict(zip(gn["node_id"], gn["recovery_days"]))
    edge_rec["node_recovery_days"] = np.maximum(
        edge_rec["from_id"].astype(str).map(node_days).fillna(0.0),
        edge_rec["to_id"].astype(str).map(node_days).fillna(0.0),
    )
    # T_e = max(T_u, T_v, interior)
    edge_rec["arc_recovery_days"] = np.maximum(
        edge_rec["recovery_days"], edge_rec["node_recovery_days"]
    )
    edge_rec = edge_rec[edge_rec["arc_recovery_days"] > 0].copy()
    edge_rec.to_csv(C.HAZARD_OUT / "helene_arc_recovery.csv", index=False)

    # ---- terminals ---------------------------------------------------
    print("\n5. Intermodal terminals")
    tr = pd.read_csv(C.TRANSFERS_FILE, low_memory=False)
    nodes = pd.read_csv(C.NODES_FILE)
    nodes["node_id"] = nodes["node_id"].astype(str)
    gnodes = gpd.GeoDataFrame(
        nodes, geometry=gpd.points_from_xy(nodes["x"], nodes["y"]),
        crs=C.PROJECT_CRS,
    )
    tnodes = gnodes[
        gnodes["node_id"].isin(
            set(tr["from_node"].astype(str)) | set(tr["to_node"].astype(str))
        )
    ]
    hit = gpd.sjoin(
        tnodes, foot[["geometry", "fips", "county", "intensity"]],
        predicate="within",
    )

    if len(hit):
        ll = hit.to_crs("EPSG:4326")
        tz = nfhl.query_zones(
            ll.geometry.x.to_numpy(), ll.geometry.y.to_numpy(), verbose=False
        )
        hit = hit.reset_index(drop=True)
        for col in tz.columns:
            hit[col] = tz[col].to_numpy()
        hit["depth_m"] = (
            hit["zone_class"].map(C.FLOOD_ZONE_DEPTH_M).fillna(0.0)
            * hit["intensity"] * severity
        )
        hit["damage_state"] = R.damage_state(hit["depth_m"].to_numpy())
        hit["asset_class"] = "intermodal_terminal"
        hit["recovery_days"] = R.recovery_days(
            hit["asset_class"], hit["damage_state"], mean_days
        )
        tr["from_node"] = tr["from_node"].astype(str)
        tr["to_node"] = tr["to_node"].astype(str)
        node_rec = dict(zip(hit["node_id"], hit["recovery_days"]))
        tr["recovery_days"] = np.maximum(
            tr["from_node"].map(node_rec).fillna(0.0),
            tr["to_node"].map(node_rec).fillna(0.0),
        )
        term = tr[tr["recovery_days"] > 0]
        term.to_csv(
            C.HAZARD_OUT / "helene_terminal_recovery.csv", index=False
        )
        print(f"   terminal nodes in footprint  {len(hit)}")
        print(
            hit[["node_id", "county", "mode", "zone_class", "depth_m",
                 "damage_state", "recovery_days"]].to_string(index=False)
        )
    else:
        term = tr.iloc[0:0]
        pd.DataFrame().to_csv(
            C.HAZARD_OUT / "helene_terminal_recovery.csv", index=False
        )
        print("   no terminals inside the footprint")

    # ---- summary -----------------------------------------------------
    damaged = edge_rec[edge_rec["worst_damage"] != "none"]
    lines = [
        f"FLOOD SCENARIO EXPOSURE  --  {C.SCENARIO_LABEL}",
        "=" * 62,
        "",
        "WHY THIS EVENT",
        "  Floods only, one real Virginia event, a geographically",
        "  coherent footprint rather than random edge removal, and",
        "  evidence that can be used for validation. Helene is the only",
        "  Virginia flood in the record that meets all of these: the USGS",
        "  Flood Event Viewer holds 94 surveyed high-water marks in",
        "  Virginia for it, against 0 for Matthew 2016, 1 for Florence",
        "  2018, 0 for Michael 2018 and 0 for Ida 2021.",
        "",
        "FOOTPRINT",
        f"  counties flooded            {len(foot)}",
        f"  area                        {foot.area.sum() / 1e6:,.0f} km2",
        f"  NWS flood events            {int(foot['n_events'].sum()):,}",
        f"  reported damage             ${foot['damage_usd'].sum():,.0f}",
        f"  USGS high-water marks       {int(foot['hwm_count'].sum())}"
        f" in {int((foot['hwm_count'] > 0).sum())} counties",
        "",
        "EXPOSURE",
        f"  edges intersecting          {pts['edge_id'].nunique():,}",
        f"  hazard points sampled       {len(gpts):,}"
        f"  (every {HAZARD_POINT_SPACING_M:.0f} m along real geometry)",
        f"  points in a mapped floodplain {int(in_plain.sum()):,}",
        f"  severity level              {C.DEFAULT_SEVERITY}"
        f" (depth multiplier {severity:.2f})",
        "",
        "DAMAGED ARCS BY MODE",
    ]
    for m, g in damaged.groupby("mode"):
        lines.append(
            f"  {m:<6} {len(g):>6,} arcs   worst-case recovery "
            f"{g['arc_recovery_days'].max():>6,.1f} days   "
            f"median {g['arc_recovery_days'].median():>5,.1f} days"
        )
    lines += ["", "DAMAGE STATES, ARCS"]
    vc = damaged["worst_damage"].value_counts().reindex(
        C.DAMAGE_STATES, fill_value=0
    )
    for s, k in vc.items():
        lines.append(f"  {s:<11} {k:>6,}")

    lines += [
        "",
        "RECOVERY SOURCES",
        "  rail      literature restoration distributions",
        "            (Climate-resilient railway networks, 2025)",
        "  terminal  literature restoration distributions",
        f"  road      {'RITIS empirical' if R.ritis_available() else 'PLACEHOLDER defaults - add RITIS export'}",
        "",
        f"Runtime {time.time() - start:,.0f} s",
    ]

    text = "\n".join(lines)
    (C.REPORTS / "helene_exposure_summary.txt").write_text(
        text, encoding="utf-8"
    )
    print("\n" + text)


if __name__ == "__main__":
    main()
