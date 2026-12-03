# US Caribbean — Island-Based Fisheries, Spawning Aggregations and Connectivity

Red hind (*Epinephelus guttatus*) and stoplight parrotfish (*Sparisoma viride*) across the Puerto Rico / US Virgin Islands EEZ, 2014–2023, with:

* **Fisheries focus:** island-based management. Puerto Rico, St. Thomas/St. John and St. Croix fleets each fish only their own area within the US EEZ. Seasonal closures protect red hind spawning aggregations: Bajo de Sico, Abrir La Sierra and Tourmaline Bank (December–February), Grammanik Bank (February–April) and Lang Bank (December–February). The Hind Bank Marine Conservation District is closed year-round. Parrotfish size limits apply in the USVI.
* **Climate and connectivity focus:** real MOM6 temperature, oxygen and currents (including the 2023 heat extreme). Long-lived pelagic larvae (40–50 days) drift among islands, so recruitment on one island can come from another's spawning aggregation.
* **Ecosystem:** turf algae as the grazing resource for parrotfish (more on hard bottom and reef), and invasive lionfish as a reef-associated predator.

| Scenario | Manifest | Question |
|---|---|---|
| Baseline | `files.csv` | Current spatial and seasonal rules |
| No spawning closures | `files_no_spawning_closures.csv` | Value of the seasonal aggregation closures |
| Expanded protection | `files_expanded_protection.csv` | All aggregation sites closed year-round, plus a USVI parrotfish moratorium from 2019-01-01 |

```bash
julia run_scenario.jl examples/USCaribbean
julia run_scenario.jl examples/USCaribbean files_no_spawning_closures.csv
julia run_scenario.jl examples/USCaribbean files_expanded_protection.csv
```

## Data (all built by `data_prep/build_inputs.py`)

| Input | Source |
|---|---|
| Grid | 0.05°, 68.6–63.8° W, 14.85–21.95° N (the whole US EEZ); 20 × 15 m layers |
| Bathymetry | NOAA NCEI ETOPO 2022, 15 arc-second |
| Ocean forcing | NOAA CEFI MOM6-COBALT NWA12 hindcast, monthly 2014–2023: 3D T, S, u, v, O₂ to 300 m, plus bottom T and O₂ (source grid; regridded and coast-filled at load) |
| Habitat | NOAA NCCOS benthic habitat maps of Puerto Rico, St. Thomas/St. John and St. Croix, crosswalked to coral reef, hard bottom, rubble, seagrass, mangrove, macroalgae, sand and mud. Deeper or unmapped sea floor uses USGS usSEABED. |
| Zones | `us_eez`: the EEZ polygon built from the usSEABED basemap arcs. Island areas and closure areas are **approximate** boxes; replace them with official CFMC/NOAA boundaries for research use. |

Rules are in `fishery_closures*.csv`: each fleet has `only` rules for its island area and the US EEZ, and `closed` rules (with months) for the aggregation sites.
