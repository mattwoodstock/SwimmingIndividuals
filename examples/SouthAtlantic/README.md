# US South Atlantic — Red Snapper Discards, Closures and Warming (NC to the Florida Keys)

Atlantic red snapper (*Lutjanus campechanus*) and black sea bass (*Centropristis striata*) from North Carolina to the Florida Keys, 2014–2023, with:

* **Fisheries focus.** Discards are the central management problem for South Atlantic red snapper. Three red snapper fleets represent it:
  * a commercial season from July onward;
  * a recreational season of a few days in July;
  * a closed-season fleet (`RS_ClosedSeason_Discards`) that retains nothing. It encounters about 1 % of red snapper schools per day, as other snapper-grouper trips do, and every fish it catches is released.

  Release (barotrauma) mortality rises with depth (`DiscardMort_a + DiscardMort_b × depth`). Spatial management covers the deepwater MPAs, the Oculina Bank HAPC and the spawning SMZs (closed May–October). Black sea bass have size limits.
* **Climate and connectivity focus.** Real MOM6 temperature, oxygen and Gulf Stream currents, 2014–2023. Larvae spawned on the shelf can be carried north by the Gulf Stream. Black sea bass, a temperate species, track warming bottom temperatures.

| Scenario | Manifest | Question |
|---|---|---|
| Baseline | `files.csv` | Current rules |
| Descending devices | `files_descending_devices.csv` | Release mortality about 40 % lower, as expected with descending devices (required since 2020) |
| Expanded closures | `files_expanded_closures.csv` | Baseline plus a seasonal (January–April) shelf bottom closure off north-east Florida and Georgia from 2019 (hypothetical) |

```bash
julia run_scenario.jl examples/SouthAtlantic
julia run_scenario.jl examples/SouthAtlantic files_descending_devices.csv
julia run_scenario.jl examples/SouthAtlantic files_expanded_closures.csv
```

Dead discards are reported per fleet in `Fishery/FisheryResults_*.csv` (`DeadDiscard_Tonnage`, `DeadDiscard_Individuals`).

## Data (all built by `data_prep/build_inputs.py`)

| Input | Source |
|---|---|
| Grid | 0.1°, 81.6–74.5° W, 24.3–36.6° N; 20 × 15 m layers |
| Bathymetry | NOAA NCEI ETOPO 2022, 15 arc-second |
| Ocean forcing | NOAA CEFI MOM6-COBALT NWA12 hindcast, monthly 2014–2023: 3D T, u, v, O₂ to 300 m; surface salinity; bottom T and O₂. Box-averaged to the model grid to keep the bundle small. |
| Habitat | USGS usSEABED gravel/sand/mud and rock for the region, plus the FWC Unified Florida Reef Tract Map in south-east Florida and the Keys. Rock samples are sparse north of Florida, so for research use replace `hard_bottom` with SEAMAP-SA hard-bottom mapping (SCDNR). |
| Zones | **Approximate** boxes for the deepwater MPAs, Oculina Bank HAPC and spawning SMZs, plus a hypothetical closure area. Replace them with official SAFMC/NOAA boundaries for research use. |

Quotas and seasons approximate recent regulations and are illustrative, not an assessment.
