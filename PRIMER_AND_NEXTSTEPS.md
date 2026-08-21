# Structure of Code
This code ultimately analyzes indirect damage of Hurricane Helene flooding to the Virginia transportation network.  

The chain is four steps.

1. **Build demand.** FAF5 gives freight flows between 132 national zones by
   mode and commodity. BTS disaggregation factors split those freight demands 
   into individual counties. Only rail-mode flows touching Virginia 
   are kept, giving ~81,000 tons/day across five commodity groups.

2. **Assign demand to network** A Guélat multimode
   multicommodity assignment routes every origin-destination pair over a
   204,206-node road/rail/water graph. This assignment under 
   undamaged freight assignments is considered the baseline assignment. 

3. **Damage the network.** NOAA storm records the intensity of the floods 
   in each county. Hazard points every 500 m along each rail edge are checked
   against FEMA's flood layer to get a depth which maps to a damage state with 
   a certain recovery time. There were 375 damaged segements across 120 days
   for Hurricane Helene. 

4. **Reassign and record difference.** On each day the closed set changes, the
   damaged arcs are *removed from the graph* and the assignment is solved
   again. The cost difference against the baseline, integrated over 120
   days, is the loss. The cost is calculated through summing up contributions
   of loss from line-haul, transfer, delay, and mode-shift. 



## Layout

```
main.py                  run everything: download → stages → figures
requirements.yaml        conda env file (main.py --install for pip)

scripts/
  download_data.py       fetch Census, NOAA, FAF5, USGS
  00_extract_hazard.py   NOAA yearly file → this flood's events
  01_build_demand.py     FAF5 + BTS factors → county OD demand
  02_assign_baseline.py  Guélat assignment on the intact network
  03_flood_scenario.py   flood → damage state → restoration time
  04_disruption_losses.py  reassign on the damaged network, cost it
  05..10                 criticality, severity sweep, mode-shift contrast,
                         connectivity diagnosis, validation, per-day flows
  figures.py             every figure, one entry point
  make_report.py         bundles figures + reports into report.html
  ingest_ritis.py        RITIS export → road recovery table (awaiting data)
  train_recovery_model.py  learned recovery times (awaiting labels)
  lib/
    config.py            every parameter, with its source
    network.py           the four-phase routing graph
    guelat.py            the assignment algorithm
    demand.py  skim.py  losses.py  recovery.py  nfhl.py  preflight.py

data_processed/          the built network, shipped gzipped
data_raw/recovery/       restoration-time tables (shipped; not downloadable)
outputs/                 nothing here is committed; all regenerated
  figures/  reports/     the 18 figures, text summaries, report.html
  baseline/ hazard/ disruption/ logs/    model data and run logs
```

`lib/config.py` is the file to read first — every number the model uses is
there with a comment saying where it came from.

## Major assumptions

**Cost function.** Cost per ton on an arc is
`length × money_rate + VOT × time`, with money rates of \$0.0742/ton-km road,
\$0.0217 rail, \$0.0093 water, and free-flow speeds of 85, 40 and 20 km/h.
Value of time is derived rather than assumed: `0.16 × commodity value per
ton / 8760`, treating freight as inventory in transit. Congestion is BPR
with α=0.15, β=4.


**Capacity.** Arc capacities of 30,000/50,000/40,000 tons/day (road/rail/
water) are proxy values. Because
only Virginia rail demand is loaded, every arc is preloaded to 60% of
capacity to stand in for the rest of the national freight task.

**Hazard.** Flood zone maps to a depth by lookup (SFHA → 1.20 m, X500 →
0.40 m), depth maps to a damage state at 0.30/0.60/1.20/2.00 m thresholds,
and damage state maps to a restoration time. Each step is a deterministic
table, so a real depth distribution is compressed to three values.

**System-optimal** The assignment is *system-optimal* because it minimises
total system cost rather than assuming each user would ship freight
based on their individual costs. System-optimal is more optimal than
user equilibrium. 

**Losses.** Only OD pairs with a feasible baseline itinerary are costed, so
the network's own gaps are not charged to the flood. Freight that cannot
move at all is reported separately in ton-days rather than folded into the
dollar figure, because it may be delayed rather than lost.

**Time integration.** Reassigning one day takes ~20 minutes, so only days
where the closed-arc set actually changes are solved — seven of them for
Helene — and each solved rate is held until the next. Day 21's rate is held
for 69 days, which is **59% of the headline number**.

### Known weak points

- **Road restoration times are placeholders** 
- **Only rail-mode FAF demand is loaded**, 1.8% of national rail tonnage.
  Truck freight is absent, so road closures cost far less here than they
  would in reality.
- **Waterways are structurally present but economically absent.** 1,533
  water edges are in the graph; no demand rides them. Minor for Virginia,
  which barges little, but nationally water carries half as much freight
  as rail.
- **10.2% of tonnage takes a rail leg shorter than 5 km**, which is a
  county-disaggregation artefact rather than real intermodal behaviour, and
  it contaminates the mode-shift term.
- **The network was built with no snapping tolerance**, which is the direct
  cause of the 51,230 road components.

## Future Work



1. **Get real road restoration data.** RITIS holds incident data
and it could be used to have accurate recovery times for 
damaged segements. The file ingest_ritis.py is already written
for when this export is availabe.


2. **Solve the routing algorithm for more days**

3. **Compare Guelat's Algorithm with user equilibrium algorithm**

### Scaling past Virginia

An extension is to run this for the whole continental US rather
than just Virginia. The entire US network is available with 204,206 nodes spanning the CONUS from the Draft Multimodal Network. All 3,144
counties are mapped to access nodes, and the hazard chain utilizes FEMA
which generalizes to the entire CONUS. 

A challenge is the the extra computing power needed. Virginia
touches **1.8%** of national rail tonnage: 28,496 kilotons a year against
1,566,017. The assignment currently solves **765 shortest-path trees per
Gauss-Seidel sweep**, from 2,286 origin and 2,226 destination nodes. A
national run draws origins and destinations from all 3,144 counties across
five commodities, which is roughly a **40× increase in tree searches** —
and stage `04` solves the whole assignment once per network state. A
2.5-hour stage becomes a multi-day one, and the arc-flow arrays grow with
it.