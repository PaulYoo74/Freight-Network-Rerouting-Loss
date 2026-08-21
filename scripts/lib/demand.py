"""
Commodity demand for the assignment.

od_commodities.csv holds one row per (origin county, destination county,
commodity group).  Counties were mapped to graph access nodes in
scripts/01_build_demand.py, so several counties can share an
access node.  The assignment works on node pairs, so rows are collapsed to

    (origin node, destination node, commodity group) -> tons/day, value

and grouped into the tree searches the algorithm actually runs: forward
from each Virginia origin, backward from each Virginia destination.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .guelat import ProductDemand
from .network import MultimodalNetwork


OD_PAIRS_FILE = C.DATA_PROCESSED / "od_pairs.csv"


def build_od_pairs(force=False) -> pd.DataFrame:
    """Collapse the county OD table onto graph node pairs."""
    if OD_PAIRS_FILE.exists() and not force:
        return pd.read_csv(
            OD_PAIRS_FILE,
            dtype={"origin_node": str, "destination_node": str,
                   "commodity_group": str},
        )

    chunks = []
    for chunk in pd.read_csv(
        C.OD_FILE,
        dtype={"origin_county": str, "destination_county": str,
               "origin_node": str, "destination_node": str},
        chunksize=500_000,
        low_memory=False,
    ):
        chunk["origin_county"] = chunk["origin_county"].str.zfill(5)
        chunk["destination_county"] = chunk["destination_county"].str.zfill(5)
        chunk["tons_daily"] = pd.to_numeric(
            chunk["tons_daily"], errors="coerce"
        ).fillna(0.0)
        chunk["value_usd"] = pd.to_numeric(
            chunk["value_usd"], errors="coerce"
        ).fillna(0.0)

        chunk = chunk[
            (chunk["tons_daily"] > 0)
            & (chunk["origin_node"] != chunk["destination_node"])
        ]

        # Virginia outbound, or inbound to Virginia from elsewhere.
        o_va = chunk["origin_county"].str[:2] == C.FOCUS_STATE_FIPS
        d_va = chunk["destination_county"].str[:2] == C.FOCUS_STATE_FIPS
        chunk["direction"] = np.where(o_va, "outbound", "inbound")
        chunk = chunk[o_va | d_va]

        chunks.append(
            chunk.groupby(
                ["origin_node", "destination_node", "commodity_group",
                 "direction"],
                as_index=False,
            )[["tons_daily", "value_usd"]].sum()
        )

    od = pd.concat(chunks, ignore_index=True)
    od = od.groupby(
        ["origin_node", "destination_node", "commodity_group", "direction"],
        as_index=False,
    )[["tons_daily", "value_usd"]].sum()

    od["value_per_ton"] = np.where(
        od["tons_daily"] > 0,
        od["value_usd"] / (od["tons_daily"] * 365.0),
        0.0,
    )
    od = od.sort_values("tons_daily", ascending=False).reset_index(drop=True)
    od.insert(0, "od_id", np.arange(len(od), dtype=np.int64))

    OD_PAIRS_FILE.parent.mkdir(parents=True, exist_ok=True)
    od.to_csv(OD_PAIRS_FILE, index=False)
    return od


def commodity_value_of_time(od: pd.DataFrame) -> dict:
    """
    VOT_p = r * value_per_ton_p / 8760   dollars per ton-hour.

    The freight is treated as inventory in transit, so its time cost is the
    carrying cost of its own value.  value_per_ton comes from FAF, which
    makes this commodity specific rather than an assumed constant.
    """
    tons = od.groupby("commodity_group")["tons_daily"].sum()
    value = od.groupby("commodity_group")["value_usd"].sum()
    vpt = value / (tons * 365.0)
    return {
        p: float(
            C.INVENTORY_CARRYING_RATE_PER_YEAR * v / C.HOURS_PER_YEAR
        )
        for p, v in vpt.items()
    }


def build_demands(net: MultimodalNetwork, od: pd.DataFrame) -> list:
    """Group the OD table into the per-product search structures."""
    vots = commodity_value_of_time(od)

    known = net.node_index
    od = od[
        od["origin_node"].isin(known) & od["destination_node"].isin(known)
    ].copy()
    od["o_row"] = od["origin_node"].map(known).astype(np.int64)
    od["d_row"] = od["destination_node"].map(known).astype(np.int64)

    demands = []
    for product, block in od.groupby("commodity_group"):
        out = block[block["direction"] == "outbound"]
        inb = block[block["direction"] == "inbound"]

        out_sources, out_targets, out_tons, out_rows = [], [], [], []
        for o_row, g in out.groupby("o_row", sort=True):
            out_sources.append(o_row)
            out_targets.append(g["d_row"].to_numpy(np.int64))
            out_tons.append(g["tons_daily"].to_numpy(np.float64))
            out_rows.append(g["od_id"].to_numpy(np.int64))

        in_sources, in_targets, in_tons, in_rows = [], [], [], []
        for d_row, g in inb.groupby("d_row", sort=True):
            in_sources.append(d_row)
            in_targets.append(g["o_row"].to_numpy(np.int64))
            in_tons.append(g["tons_daily"].to_numpy(np.float64))
            in_rows.append(g["od_id"].to_numpy(np.int64))

        demands.append(
            ProductDemand(
                product=product,
                vot=vots[product],
                out_sources=np.array(out_sources, dtype=np.int64),
                out_targets=out_targets,
                out_tons=out_tons,
                out_rows=out_rows,
                in_sources=np.array(in_sources, dtype=np.int64),
                in_targets=in_targets,
                in_tons=in_tons,
                in_rows=in_rows,
                total_tons=float(block["tons_daily"].sum()),
            )
        )

    return sorted(demands, key=lambda d: -d.total_tons)
