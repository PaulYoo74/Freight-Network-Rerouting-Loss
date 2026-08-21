# Overview

Estimates what it costs to reroute freight around flood damage, using a
Guélat multimode multiproduct assignment on the USDOT multimodal network.
Demonstrated on Hurricane Helene, 26–30 September 2024: **\$58.9M** in added
transport cost over 120 days, across 375 damaged segments in 38 counties.

## How to run it

Before running it, download the FAF rails_origin and rails_destination commodity csv files from bts.gov/faf/county and download the zip files containing all states, not just Virginia.

From the repository root. Three commands, in this order.

```bash
# 1. install the dependencies -- either of these
conda env create -f requirements.yaml && conda activate assip-freight
python3 main.py --install        # if you do not have conda; pip, reads the same file

# 2. start the run
python3 main.py
```

It will get partway through and stop, because one download cannot be
scripted (see the Data section below). Fetch those two files, then:

```bash
# 3. continue -- it picks up exactly where it stopped
python3 main.py
```

That is all. `python3 main.py` with no flags is the whole pipeline: it
downloads the public source data and runs every stage through to the
figures and `report.html`. Budget about 6.5 hours, most of it in stage
`04`. Rerunning it is always safe — completed stages are skipped.

These flags change what it does; none is needed for a normal run.

```bash
python3 main.py --list       # print the stages and which are done, run nothing
python3 main.py --headline   # skip the 6 optional analyses, run the other 8
python3 main.py --from 03    # resume at a stage
python3 main.py --only figures report   # run just these stages
python3 main.py --force      # rerun even if the output exists
```

## The stages

**A note on running** Finished stages of individual files are detected by availability of output files and skipped, so an interrupted run can find where it stopped. Furthermore, each stage listed below is an independent script that can be run on its own. If a run is missing necessary inputs, it says which file and which command produces it, and then it resumes.

| | | |
|---|---|---|
| `download_data.py` | 25 min | fetch Census, NOAA, FAF5, USGS |
| `00_extract_hazard.py` | 10 s | NOAA yearly file → this flood's events |
| `01_build_demand.py` | 12 min | FAF5 + BTS factors → county OD demand |
| `02_assign_baseline.py` | 22 min | Guélat assignment, intact network |
| `03_flood_scenario.py` | 2 min | flood → damage state → restoration time |
| `04_disruption_losses.py` | 2.5 h | reassign on the damaged network, cost it |
| `figures.py` | 3 min | every figure |

Those seven produce the headline result. Running the following scripts are optional, but necessary for obtaining results from the study such as identifying critical infrastructure.
`05_criticality`, `06_severity_sweep`, `07_modeshift_contrast`,
`08_network_connectivity`, `09_validation`, `10_diversion_flows`,
`make_report` (builds `report.html`).

`figures.py` never stops — it skips whatever it lacks data for, so it is
always safe to run.

## Data

**Ships with the repo** — the built network, 40 MB gzipped:
`nodes.csv.gz` (204,206 nodes), `edges.csv.gz` (233,940 edges: 182,480
road, 49,927 rail, 1,533 water), `transfers.csv.gz` (436 arcs at 218
intermodal terminals), and the restoration-time tables in
`data_raw/recovery/`. Every script reads `.csv.gz` directly.

**Downloaded by `download_data.py`** into `data_raw/`, about 680 MB:

| Source | Goes in | Needed by | |
|---|---|---|---|
| [FAF5 Regional Database](https://www.bts.gov/faf) 2018–2024 | `faf/` | `01` | required |
| [FAF5 County Disaggregation](https://www.bts.gov/faf) rail origin + destination factors | `county_factors/` | `01` | **by hand** |
| [Census `cb_2024_us_county_20m`](https://www2.census.gov/geo/tiger/GENZ2024/shp/cb_2024_us_county_20m.zip) | `counties/` | `01`, `03`, `10`, figures | required |
| [NOAA Storm Events 2024](https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/) | `hazard/` | `00` | required |
| [USGS high-water marks](https://stn.wim.usgs.gov/fev/#2024Helene) | `hazard/` | `09` | optional |

FEMA's National Flood Hazard Layer is queried live during `03` — nothing to
download. You do not need the USDOT network or the BTS facility list; those
became the files that ship.

## Background

[PRIMER_AND_NEXTSTEPS.md](PRIMER_AND_NEXTSTEPS.md) — what the model does,
how the repo is structured, assumptions, and future work.

## Results

Results will be logged in the outputs/ folder.

```
outputs/figures/            18 figures
outputs/reports/            8 text summaries
outputs/reports/report.html one file with every figure and summary in it
outputs/logs/               the run log
```

Open that one file in any browser.

## Running a different flood

Four settings in `scripts/lib/config.py`: `NOAA_STORM_EVENTS_YEAR`,
`SCENARIO_START`, `SCENARIO_END`, `FOCUS_STATE_FIPS`. Change them, download
the matching NOAA year, rerun from `00`. Nothing else is Helene-specific.


# Freight-Network-Rerouting-Loss
