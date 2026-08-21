"""
Central parameter file for the Virginia multimodal freight disruption model.

Every number here is a modelling assumption. Each is documented with the
source or the reasoning behind it, so the values can be defended in the
paper and changed in one place for sensitivity analysis.

The pipeline, in run order:

    01_build_demand.py         FAF5 + BTS county factors -> OD demand
    02_assign_baseline.py      Guelat assignment on the intact network
    03_flood_scenario.py       flood -> damage state -> restoration time
    04_disruption_losses.py    reassign on the damaged network, cost it
"""

from __future__ import annotations

import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent.parent

DATA_RAW = BASE_DIR / "data_raw"
DATA_PROCESSED = BASE_DIR / "data_processed"
OUTPUTS = BASE_DIR / "outputs"

def _resolve(name):
    """
    Use the plain CSV when it is present, otherwise the gzipped copy that
    ships with the repository.  pandas and geopandas read .csv.gz natively,
    so nothing downstream needs to know which one it got.
    """
    plain = DATA_PROCESSED / name
    return plain if plain.exists() else DATA_PROCESSED / (name + ".gz")


NODES_FILE = _resolve("nodes.csv")
TRANSFERS_FILE = _resolve("transfers.csv")
OD_FILE = DATA_PROCESSED / "od_commodities.csv"
COUNTY_NODE_FILE = DATA_PROCESSED / "county_to_road_node.csv"

# The NMFN highway layer fragments into disconnected components, which
# strands 7.3% of county access nodes away from every intermodal terminal
# and is the whole reason 15% of demand has no itinerary.  See
# scripts/08_network_connectivity.py.  Set ASSIP_NETWORK=repaired to run
# on the version with the topology gaps bridged; results then land in a
# separate set of output folders so the two runs never overwrite one
# another.
NETWORK_VARIANT = os.environ.get("ASSIP_NETWORK", "original").strip().lower()

if NETWORK_VARIANT == "repaired":
    EDGES_FILE = _resolve("edges_connected.csv")
    _TAG = "_repaired"
else:
    NETWORK_VARIANT = "original"
    EDGES_FILE = _resolve("edges.csv")
    _TAG = ""

COUNTY_SHP = DATA_RAW / "counties" / "cb_2024_us_county_20m.shp"

HAZARD_DIR = DATA_RAW / "hazard"
RECOVERY_DIR = DATA_RAW / "recovery"

BASELINE_DIR = OUTPUTS / f"baseline{_TAG}"
HAZARD_OUT = OUTPUTS / "hazard"          # hazard exposure is network independent
DISRUPTION_OUT = OUTPUTS / f"disruption{_TAG}"

# Every human-readable summary lands here, whichever stage wrote it, so
# results can be read without hunting through the per-stage data folders.
REPORTS = OUTPUTS / "reports"
LOGS = OUTPUTS / "logs"

# outputs/ is not in the repository -- it is all regenerated -- so a fresh
# clone does not have these folders.  Several stages write a summary
# straight into REPORTS without creating it first, which worked only while
# the folder was version controlled.  Creating them here, once, means no
# stage has to remember.
for _d in (OUTPUTS, REPORTS, LOGS):
    _d.mkdir(parents=True, exist_ok=True)

# The network is stored in EPSG:5070 (CONUS Albers Equal Area, metres).
PROJECT_CRS = "EPSG:5070"


FOCUS_STATE_FIPS = "51"          # Virginia

COMMODITY_LABELS = {
    "sctg0109": "Agricultural products",
    "sctg1014": "Gravel and mining products",
    "sctg1519": "Coal and other energy products",
    "sctg2033": "Chemical, wood and metals",
    "sctg3499": "Manufactured goods, mixed freight, waste and unknown",
}


#
# For product p on arc a the average cost per ton is
#
#     c_a^p(v) = L_a * kappa_m           money, $ per ton
#              + VOT_p * t_a(v)          time,  $ per ton
#
# with a BPR-type congestion term on the travel time
#
#     t_a(v) = (L_a / u_m) * (1 + alpha * (x_a / K_a) ** beta)
#
# where x_a is the total load on the arc including background traffic.
# This is the c_a^p(v) of Guelat, Florian & Crainic (1990): a cost that
# depends on the mode, the product and the flow already on the link.

# --- money cost, US dollars per ton-kilometre -------------------------
#
# road   ATRI, "An Analysis of the Operational Costs of Trucking" (2024):
#        marginal cost ~ $2.27 per mile.  At an average truckload payload
#        of ~19 short tons this is ~$0.119/ton-mile = $0.074/ton-km.
# rail   STB Class I waybill statistics: average revenue ~ $0.042 per
#        ton-mile; carload line-haul cost is lower.  $0.035/ton-mile
#        = $0.0217/ton-km is used as the line-haul cost.
# water  Inland barge, ~$0.015/ton-mile = $0.0093/ton-km.

MONEY_COST_PER_TON_KM = {
    "road": 0.0742,
    "rail": 0.0217,
    "water": 0.0093,
}

# --- free-flow speeds, kilometres per hour ----------------------------
#
# road   85 km/h sustained highway speed for line-haul trucking.
# rail   40 km/h.  Class I average train speed is ~35-40 km/h once
#        terminal dwell is excluded (AAR performance measures).
# water  20 km/h for inland barge tows.

FREE_FLOW_SPEED_KPH = {
    "road": 85.0,
    "rail": 40.0,
    "water": 20.0,
}

# --- intermodal transfer -----------------------------------------------
#
# Handling cost of a road<->rail transfer at a BTS TOFC/COFC facility:
# lift, terminal handling and short drayage.  $10/ton is representative
# of published transload and intermodal lift charges.
#
# Transfer time is terminal dwell: 12 hours.

TRANSFER_COST_PER_TON = 10.0
TRANSFER_TIME_HR = 12.0

# --- value of time ------------------------------------------------------
#
# The time cost of freight is treated as an inventory carrying cost:
#
#     VOT_p = r * value_per_ton_p / 8760      $ per ton-hour
#
# r = 0.16 per year covers cost of capital, depreciation, insurance and
# obsolescence.  value_per_ton_p comes straight from the FAF value and
# tonnage columns, so the value of time is commodity specific and data
# driven rather than assumed.

INVENTORY_CARRYING_RATE_PER_YEAR = 0.16
HOURS_PER_YEAR = 8760.0

# --- congestion ---------------------------------------------------------
#
# BPR coefficients.  alpha = 0.15, beta = 4 are the standard values.

BPR_ALPHA = 0.15
BPR_BETA = 4.0

# Nominal arc capacity in tons per day.  These are strategic-planning
# proxies, not engineering capacities.
CAPACITY_TONS_PER_DAY = {
    "road": 30_000.0,
    "rail": 50_000.0,
    "water": 40_000.0,
}
TRANSFER_CAPACITY_TONS_PER_DAY = 6_000.0

# The model only carries Virginia-related FAF rail demand.  The rest of
# the national freight task still occupies the same infrastructure, so
# each arc is preloaded to this fraction of its capacity.  Without it the
# network would look empty and the congestion term would never bind.
# Run the model at 0.0 as a sensitivity test.
BACKGROUND_UTILISATION = 0.60


# Gauss-Seidel sweeps over products; one linear-approximation
# (Frank-Wolfe) step per product per sweep, with an exact line search.
GUELAT_MAX_ITERATIONS = 15
GUELAT_MAX_ITERATIONS_WARMSTART = 8
GUELAT_RELATIVE_GAP_TOL = 1e-4

# Disrupted solves get a looser tolerance.  Once mode shift is allowed the
# rail-versus-truck choice is discrete -- a shipment either pays the
# mode-shift penalty or it does not -- so the linearised subproblem cannot
# close the last fraction of the gap and it plateaus around 2e-4.  The
# objective is flat to five significant figures well before that, so
# iterating to 1e-4 buys nothing but runtime.
GUELAT_RELATIVE_GAP_TOL_DISRUPTED = 5e-4

GUELAT_LINE_SEARCH_STEPS = 24


#
# FAF told us these tons moved by rail, so the assignment must reproduce
# a rail-based itinerary:
#
#     road access -> road_to_rail -> rail -> rail_to_road -> road egress
#
# PRE_RAIL    on the road network, before any transfer
# RAIL_ENTRY  just transferred to rail, must now use a real rail arc
# ON_RAIL     moving on the rail network
# POST_RAIL   on the road network, after leaving rail
#
# Arriving at the destination in POST_RAIL is a rail itinerary.
# Arriving in PRE_RAIL is a truck-only itinerary; it is forbidden in the
# baseline and allowed under disruption, which is how a mode shift
# appears in the results.

PRE_RAIL = 0
RAIL_ENTRY = 1
ON_RAIL = 2
POST_RAIL = 3
N_PHASES = 4

PHASE_NAMES = {
    PRE_RAIL: "pre_rail",
    RAIL_ENTRY: "rail_entry",
    ON_RAIL: "on_rail",
    POST_RAIL: "post_rail",
}

# Penalty applied to freight that FAF recorded as rail but that the
# disrupted network can only carry by truck.  It represents contract
# renegotiation, equipment repositioning and the loss of rail economics.
# It is on top of the (much higher) truck line-haul cost.
MODE_SHIFT_PENALTY_PER_TON = 25.0


#
# Hurricane Helene, 26-30 September 2024, southwest and central Virginia.
#
# Chosen because it is the only Virginia flood in the record that meets
# every condition set for the scenario:
#   - it is a flood, not another hazard;
#   - it is a real historical Virginia event;
#   - usable evidence exists: 94 USGS surveyed high-water marks in
#     Virginia (Matthew 2016 has 0, Florence 2018 has 1, Michael 2018
#     has 0, Ida 2021 has 0);
#   - the footprint is geographically coherent, so many nearby assets
#     fail together instead of one isolated edge being removed;
#   - it intersects both rail line-haul and intermodal terminals.

SCENARIO_NAME = "helene_2024"
SCENARIO_LABEL = "Hurricane Helene, 26-30 September 2024"

USGS_STN_EVENT_ID = 346          # "2024 Helene" in the USGS Flood Event Viewer
NOAA_STORM_EVENTS_YEAR = 2024
SCENARIO_START = "2024-09-25"
SCENARIO_END = "2024-10-02"

# The NOAA event types that count as flooding for this study.  Wind and
# surge damage are out of scope; the model is about water on the track.
FLOOD_EVENT_TYPES = ("Flood", "Flash Flood")

# Severity multipliers applied to the modelled flood depth.  The central
# case reproduces the observed event; the others are the "several flood
# severities" sensitivity.
SEVERITY_LEVELS = {
    "S1_moderate": 0.70,
    "S2_observed": 1.00,
    "S3_severe": 1.40,
}
DEFAULT_SEVERITY = "S2_observed"

# Days at which the disrupted network is reassigned.  Recovery times are
# discrete, so the network only changes at a handful of breakpoints;
# these days span the restoration of track, embankment and terminals.
ANALYSIS_DAYS = [0, 1, 3, 7, 14, 21, 30, 45, 60, 90, 120]

# The horizon must reach past the slowest restoration in the scenario
# (extensive rail-bridge scour, 119 days) or the last solved day would be
# integrated over a zero-length interval and the tail of the recovery
# would silently contribute nothing.
ANALYSIS_HORIZON_DAYS = 120


#
# Flood depth at an asset -> damage state -> restoration time.
#
# Thresholds are inundation depth above the running surface, in metres.
# Track and embankment damage under flooding is driven by scour and
# saturation of the sub-ballast, so shallow standing water suspends
# operations while deeper, faster water removes material.

FLOOD_DEPTH_THRESHOLDS_M = {
    "none": 0.30,
    "minor": 0.60,
    "moderate": 1.20,
    "extensive": 2.00,
    # anything deeper is "complete"
}
DAMAGE_STATES = ["none", "minor", "moderate", "extensive", "complete"]

# Representative inundation depth by FEMA flood-zone class, in metres,
# before the event-intensity and severity multipliers are applied.
#   SFHA  = Special Flood Hazard Area, the 1% annual chance floodplain
#           (zones A, AE, AH, AO, AR, A99, V, VE)
#   X500  = 0.2% annual chance flood hazard (shaded zone X)
FLOOD_ZONE_DEPTH_M = {
    "SFHA": 1.20,
    "X500": 0.40,
    "NONE": 0.00,
}

# Rail bridges take far longer to restore than embankment, so they are
# separated. The network layer has no bridge attribute, so a rail arc is
# treated as bridge-like when it crosses mapped surface water.
RAIL_BRIDGE_MIN_LENGTH_KM = 0.05

# Terminals are separate assets: a road-rail transfer is only possible
# while its terminal is functional.
