"""
Build county-level rail commodity OD inputs for the multimodal graph.

Keeps your existing:
    data_processed/nodes.csv
    data_processed/edges.csv
    data_processed/transfers.csv

Reads:
    data_raw/faf/FAF5.7.1_2018-2024.csv
    data_raw/county_factors/rail_origin_factors.csv
    data_raw/county_factors/rail_destination_factors.csv
    data_raw/counties/cb_2024_us_county_20m.shp

Writes:
    data_processed/county_to_road_node.csv
    data_processed/county_od_rail.csv
    data_processed/od_commodities.csv

Initial scope:
    - FAF year 2022
    - rail mode only
    - official five BTS commodity groups
    - OD records involving Virginia counties
      Change FOCUS_STATE_FIPS to None for the entire United States.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Iterable

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import config as C
from lib import preflight


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_RAW = BASE_DIR / "data_raw"
DATA_PROCESSED = BASE_DIR / "data_processed"

FAF_DIR = DATA_RAW / "faf"
FACTOR_DIR = DATA_RAW / "county_factors"
COUNTY_DIR = DATA_RAW / "counties"

NODES_FILE = C.NODES_FILE      # .csv locally, .csv.gz from a fresh clone

YEAR = 2022
FAF_MODE_RAIL = 2

# Start with Virginia-related rail flows so the first run stays manageable.
# Set to None later for full-US county-to-county disaggregation.
FOCUS_STATE_FIPS: str | None = "51"

# County representative points farther than this from the designated road
# network are flagged and excluded from assignment-ready OD.
MAX_ACCESS_DISTANCE_M = 100_000

PROJECT_CRS = "EPSG:5070"
FLUSH_ROWS = 200_000

COMMODITY_LABELS = {
    "sctg0109": "Agricultural products",
    "sctg1014": "Gravel and mining products",
    "sctg1519": "Coal and other energy products",
    "sctg2033": "Chemical, wood and metals",
    "sctg3499": "Manufactured goods, mixed freight, waste and unknown",
}


def find_one(folder: Path, pattern: str) -> Path:
    matches = sorted(folder.glob(pattern))
    if not matches:
        raise FileNotFoundError(
            f"No file matching {pattern!r} found in {folder.resolve()}"
        )
    if len(matches) > 1:
        print(f"Warning: multiple matches for {pattern}; using {matches[0].name}")
    return matches[0]


def sctg_group(code: object) -> str:
    """Convert a two-digit SCTG code to the official five-group BTS code."""
    value = int(float(code))
    if 1 <= value <= 9:
        return "sctg0109"
    if 10 <= value <= 14:
        return "sctg1014"
    if 15 <= value <= 19:
        return "sctg1519"
    if 20 <= value <= 33:
        return "sctg2033"
    return "sctg3499"


def normalize_fips(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(5)
    )


def cross_join(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    if left.empty or right.empty:
        return pd.DataFrame()
    return left.merge(right, how="cross")


def write_rows(
    rows: list[dict[str, object]],
    output_file: Path,
    header_written: bool,
) -> bool:
    if not rows:
        return header_written

    frame = pd.DataFrame(rows)
    frame.to_csv(
        output_file,
        mode="a" if header_written else "w",
        header=not header_written,
        index=False,
    )
    rows.clear()
    return True


# Step 1: map every county to the nearest road/highway graph node

def build_county_node_mapping() -> pd.DataFrame:
    county_file = find_one(COUNTY_DIR, "*county*.shp")

    print(f"Reading counties: {county_file}")
    counties = gpd.read_file(county_file)

    required_county_columns = {"STATEFP", "COUNTYFP", "NAME", "geometry"}
    missing = required_county_columns - set(counties.columns)
    if missing:
        raise ValueError(f"County shapefile is missing columns: {sorted(missing)}")

    # Keep the 50 states and DC. This removes territories for the first version.
    counties = counties[
        counties["STATEFP"].astype(str).str.zfill(2).isin(
            {
                "01", "02", "04", "05", "06", "08", "09", "10", "11", "12",
                "13", "15", "16", "17", "18", "19", "20", "21", "22", "23",
                "24", "25", "26", "27", "28", "29", "30", "31", "32", "33",
                "34", "35", "36", "37", "38", "39", "40", "41", "42", "44",
                "45", "46", "47", "48", "49", "50", "51", "53", "54", "55",
                "56",
            }
        )
    ].copy()

    counties["county_fips"] = (
        counties["STATEFP"].astype(str).str.zfill(2)
        + counties["COUNTYFP"].astype(str).str.zfill(3)
    )
    counties["state_fips"] = counties["STATEFP"].astype(str).str.zfill(2)
    counties["county_name"] = counties["NAME"].astype(str)

    counties = counties.to_crs(PROJECT_CRS)

    # representative_point() is guaranteed to lie inside the polygon.
    county_points = counties[
        ["county_fips", "state_fips", "county_name", "geometry"]
    ].copy()
    county_points["geometry"] = county_points.geometry.representative_point()

    print(f"Reading graph nodes: {NODES_FILE}")
    nodes = pd.read_csv(NODES_FILE)

    required_node_columns = {"node_id", "mode", "x", "y"}
    missing = required_node_columns - set(nodes.columns)
    if missing:
        raise ValueError(f"nodes.csv is missing columns: {sorted(missing)}")

    print("Node mode values:", sorted(nodes["mode"].dropna().astype(str).unique()))

    road_labels = {"road", "roads", "highway", "highways"}
    road_nodes = nodes[
        nodes["mode"].astype(str).str.lower().isin(road_labels)
    ].copy()

    if road_nodes.empty:
        raise ValueError(
            "No road/highway nodes found. Update road_labels to match your mode column."
        )

    x_abs_max = pd.to_numeric(road_nodes["x"], errors="coerce").abs().max()
    y_abs_max = pd.to_numeric(road_nodes["y"], errors="coerce").abs().max()

    input_crs = (
        "EPSG:4326"
        if x_abs_max <= 180 and y_abs_max <= 90
        else PROJECT_CRS
    )

    road_nodes_gdf = gpd.GeoDataFrame(
        road_nodes,
        geometry=[
            Point(float(x), float(y))
            for x, y in zip(road_nodes["x"], road_nodes["y"])
        ],
        crs=input_crs,
    ).to_crs(PROJECT_CRS)

    nearest = gpd.sjoin_nearest(
        county_points,
        road_nodes_gdf[["node_id", "geometry"]],
        how="left",
        distance_col="access_distance_m",
    )

    nearest = nearest.drop_duplicates("county_fips").copy()
    nearest["access_ok"] = (
        nearest["access_distance_m"] <= MAX_ACCESS_DISTANCE_M
    )

    nearest["county_x"] = nearest.geometry.x
    nearest["county_y"] = nearest.geometry.y

    output = nearest[
        [
            "county_fips",
            "state_fips",
            "county_name",
            "node_id",
            "access_distance_m",
            "access_ok",
            "county_x",
            "county_y",
        ]
    ].rename(columns={"node_id": "road_node_id"})

    output_file = DATA_PROCESSED / "county_to_road_node.csv"
    output.to_csv(output_file, index=False)
    print(f"Saved {len(output):,} county-node mappings: {output_file}")

    return output


# Step 2: disaggregate FAF rail flows from FAF zones to counties

def load_factors() -> tuple[pd.DataFrame, pd.DataFrame]:
    origin_file = find_one(FACTOR_DIR, "rail_origin_factors.csv")
    destination_file = find_one(FACTOR_DIR, "rail_destination_factors.csv")

    print(f"Reading origin factors: {origin_file}")
    origin = pd.read_csv(origin_file)

    print(f"Reading destination factors: {destination_file}")
    destination = pd.read_csv(destination_file)

    required_origin = {"dms_orig", "dms_orig_cnty", "sctgG5", "f_orig"}
    required_destination = {
        "dms_dest",
        "dms_dest_cnty",
        "sctgG5",
        "f_dest",
    }

    missing = required_origin - set(origin.columns)
    if missing:
        raise ValueError(f"Origin factor file missing: {sorted(missing)}")

    missing = required_destination - set(destination.columns)
    if missing:
        raise ValueError(f"Destination factor file missing: {sorted(missing)}")

    origin = origin[list(required_origin)].copy()
    destination = destination[list(required_destination)].copy()

    origin["origin_county"] = normalize_fips(origin["dms_orig_cnty"])
    destination["destination_county"] = normalize_fips(
        destination["dms_dest_cnty"]
    )

    origin["origin_state"] = origin["origin_county"].str[:2]
    destination["destination_state"] = destination[
        "destination_county"
    ].str[:2]

    origin["dms_orig"] = pd.to_numeric(origin["dms_orig"], errors="coerce")
    destination["dms_dest"] = pd.to_numeric(
        destination["dms_dest"], errors="coerce"
    )

    origin["f_orig"] = pd.to_numeric(origin["f_orig"], errors="coerce")
    destination["f_dest"] = pd.to_numeric(
        destination["f_dest"], errors="coerce"
    )

    origin = origin.dropna(subset=["dms_orig", "f_orig"])
    destination = destination.dropna(subset=["dms_dest", "f_dest"])

    return origin, destination


def load_faf_rail_flows() -> pd.DataFrame:
    faf_file = find_one(FAF_DIR, "FAF5*2018-2024*.csv")
    print(f"Reading FAF flows: {faf_file}")

    tons_col = f"tons_{YEAR}"
    value_col = f"value_{YEAR}"

    needed = {
        "dms_orig",
        "dms_dest",
        "dms_mode",
        "sctg2",
        tons_col,
        value_col,
    }

    header = pd.read_csv(faf_file, nrows=0)
    missing = needed - set(header.columns)
    if missing:
        raise ValueError(
            f"FAF file is missing columns: {sorted(missing)}\n"
            f"Available columns: {header.columns.tolist()}"
        )

    chunks: list[pd.DataFrame] = []

    for chunk in pd.read_csv(
        faf_file,
        usecols=list(needed),
        chunksize=250_000,
    ):
        chunk = chunk[
            pd.to_numeric(chunk["dms_mode"], errors="coerce")
            == FAF_MODE_RAIL
        ].copy()

        if chunk.empty:
            continue

        chunk["sctgG5"] = chunk["sctg2"].map(sctg_group)
        chunk[tons_col] = pd.to_numeric(chunk[tons_col], errors="coerce")
        chunk[value_col] = pd.to_numeric(chunk[value_col], errors="coerce")

        chunk = chunk.dropna(
            subset=["dms_orig", "dms_dest", tons_col, value_col]
        )

        chunks.append(
            chunk[
                ["dms_orig", "dms_dest", "sctgG5", tons_col, value_col]
            ]
        )

    if not chunks:
        raise RuntimeError("No FAF rail records were found.")

    flows = pd.concat(chunks, ignore_index=True)

    # Official BTS county factors use five commodity groups.
    flows = (
        flows.groupby(
            ["dms_orig", "dms_dest", "sctgG5"],
            as_index=False,
        )[[tons_col, value_col]]
        .sum()
    )

    flows = flows[
        (flows[tons_col] > 0)
        & flows["dms_orig"].notna()
        & flows["dms_dest"].notna()
    ].copy()

    print(f"Grouped FAF rail flow rows: {len(flows):,}")
    return flows


def disaggregate_to_counties() -> Path:
    origin_factors, destination_factors = load_factors()
    flows = load_faf_rail_flows()

    origin_lookup = {
        key: group.reset_index(drop=True)
        for key, group in origin_factors.groupby(["dms_orig", "sctgG5"])
    }
    destination_lookup = {
        key: group.reset_index(drop=True)
        for key, group in destination_factors.groupby(
            ["dms_dest", "sctgG5"]
        )
    }

    output_file = DATA_PROCESSED / "county_od_rail.csv"
    if output_file.exists():
        output_file.unlink()

    rows: list[dict[str, object]] = []
    header_written = False
    kept_pairs = 0

    tons_col = f"tons_{YEAR}"
    value_col = f"value_{YEAR}"

    for i, flow in enumerate(flows.itertuples(index=False), start=1):
        dms_orig = getattr(flow, "dms_orig")
        dms_dest = getattr(flow, "dms_dest")
        commodity = getattr(flow, "sctgG5")
        faf_tons_thousand = float(getattr(flow, tons_col))
        faf_value_million = float(getattr(flow, value_col))

        origins = origin_lookup.get((dms_orig, commodity))
        destinations = destination_lookup.get((dms_dest, commodity))

        if origins is None or destinations is None:
            continue

        if FOCUS_STATE_FIPS is None:
            pairs = cross_join(origins, destinations)
        else:
            origins_focus = origins[
                origins["origin_state"] == FOCUS_STATE_FIPS
            ]
            origins_other = origins[
                origins["origin_state"] != FOCUS_STATE_FIPS
            ]
            destinations_focus = destinations[
                destinations["destination_state"] == FOCUS_STATE_FIPS
            ]

            # A: Virginia origins to all destinations.
            pairs_a = cross_join(origins_focus, destinations)

            # B: non-Virginia origins to Virginia destinations.
            # Excluding Virginia origins prevents duplicates for VA-to-VA.
            pairs_b = cross_join(origins_other, destinations_focus)

            pairs = pd.concat(
                [pairs_a, pairs_b],
                ignore_index=True,
            )

        if pairs.empty:
            continue

        for pair in pairs.itertuples(index=False):
            factor = float(pair.f_orig) * float(pair.f_dest)

            tons_annual = faf_tons_thousand * 1_000.0 * factor
            value_usd = faf_value_million * 1_000_000.0 * factor

            if tons_annual <= 0:
                continue

            rows.append(
                {
                    "origin_faf_zone": int(dms_orig),
                    "destination_faf_zone": int(dms_dest),
                    "origin_county": pair.origin_county,
                    "destination_county": pair.destination_county,
                    "commodity_group": commodity,
                    "commodity_name": COMMODITY_LABELS[commodity],
                    "faf_mode": "rail",
                    "year": YEAR,
                    "tons_annual": tons_annual,
                    "tons_daily": tons_annual / 365.0,
                    "value_usd": value_usd,
                    "value_per_ton_usd": (
                        value_usd / tons_annual if tons_annual else 0.0
                    ),
                }
            )
            kept_pairs += 1

        if len(rows) >= FLUSH_ROWS:
            header_written = write_rows(rows, output_file, header_written)
            print(
                f"Processed {i:,}/{len(flows):,} FAF rows; "
                f"wrote {kept_pairs:,} county OD rows"
            )

    header_written = write_rows(rows, output_file, header_written)

    if not header_written:
        raise RuntimeError(
            "No county OD rows were written. Check factor and FAF columns."
        )

    print(f"Saved county rail OD: {output_file}")
    return output_file


# Step 3: attach OD counties to the multimodal graph

def build_assignment_od(
    county_od_file: Path,
    county_mapping: pd.DataFrame,
) -> None:
    print("Attaching county OD records to graph road nodes...")

    origin_map = county_mapping[
        [
            "county_fips",
            "road_node_id",
            "access_distance_m",
            "access_ok",
        ]
    ].rename(
        columns={
            "county_fips": "origin_county",
            "road_node_id": "origin_node",
            "access_distance_m": "origin_access_distance_m",
            "access_ok": "origin_access_ok",
        }
    )

    destination_map = county_mapping[
        [
            "county_fips",
            "road_node_id",
            "access_distance_m",
            "access_ok",
        ]
    ].rename(
        columns={
            "county_fips": "destination_county",
            "road_node_id": "destination_node",
            "access_distance_m": "destination_access_distance_m",
            "access_ok": "destination_access_ok",
        }
    )

    output_file = DATA_PROCESSED / "od_commodities.csv"
    if output_file.exists():
        output_file.unlink()

    header_written = False
    total_written = 0

    for chunk in pd.read_csv(
        county_od_file,
        dtype={
            "origin_county": str,
            "destination_county": str,
        },
        chunksize=250_000,
    ):
        chunk["origin_county"] = chunk["origin_county"].str.zfill(5)
        chunk["destination_county"] = chunk[
            "destination_county"
        ].str.zfill(5)

        chunk = chunk.merge(origin_map, on="origin_county", how="left")
        chunk = chunk.merge(
            destination_map,
            on="destination_county",
            how="left",
        )

        chunk = chunk[
            chunk["origin_node"].notna()
            & chunk["destination_node"].notna()
            & chunk["origin_access_ok"].fillna(False)
            & chunk["destination_access_ok"].fillna(False)
            & (chunk["origin_node"] != chunk["destination_node"])
        ].copy()

        chunk["required_mode"] = "rail"

        columns = [
            "origin_county",
            "destination_county",
            "origin_node",
            "destination_node",
            "commodity_group",
            "commodity_name",
            "required_mode",
            "year",
            "tons_annual",
            "tons_daily",
            "value_usd",
            "value_per_ton_usd",
            "origin_access_distance_m",
            "destination_access_distance_m",
        ]

        chunk[columns].to_csv(
            output_file,
            mode="a" if header_written else "w",
            header=not header_written,
            index=False,
        )

        header_written = True
        total_written += len(chunk)

    print(f"Saved {total_written:,} assignment-ready OD rows: {output_file}")


def main() -> None:
    preflight.require(
        NODES_FILE,
        COUNTY_DIR,
        FAF_DIR,
        FACTOR_DIR,
    )
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    print("\nSTEP 1: county -> road-node mapping")
    county_mapping = build_county_node_mapping()

    print("\nSTEP 2: FAF rail -> county rail OD")
    county_od_file = disaggregate_to_counties()

    print("\nSTEP 3: county OD -> graph nodes")
    build_assignment_od(county_od_file, county_mapping)

    print("\nDone.")
    print("Keep these files:")
    print(f"  {DATA_PROCESSED / 'nodes.csv'}")
    print(f"  {DATA_PROCESSED / 'edges.csv'}")
    print(f"  {DATA_PROCESSED / 'transfers.csv'}")
    print(f"  {DATA_PROCESSED / 'county_to_road_node.csv'}")
    print(f"  {DATA_PROCESSED / 'county_od_rail.csv'}")
    print(f"  {DATA_PROCESSED / 'od_commodities.csv'}")


if __name__ == "__main__":
    main()
