# Red Snapper (*Lutjanus campechanus*) — Northern Gulf Shelf Example

This example exercises the new SwimmingIndividuals capabilities together:

| Capability | How this example uses it |
|---|---|
| **3D, date-indexed NetCDF forcing** | Real NOAA CEFI regional MOM6-COBALT (NWA12) 2019 monthly hindcast: temperature, salinity, O₂ and currents on 23 native z-levels (0–212 m), plus bottom temperature and bottom O₂ (`ocean_forcing_2019.nc`, `ocean_forcing.csv`). The model regrids it to 0.1° × 20 layers of 10 m and blends records linearly in time. |
| **Automated ocean-model downloads** | `ocean_fetch.csv` (CEFI/MOM6), `ocean_fetch_hycom.csv`, and `ocean_fetch_glorys.csv` pull full-resolution, multi-year forcing for the same domain. |
| **Reynolds-number advection** | Pelagic larvae (2.5 mm, Re ≈ 7) drift at 20 m (`Larval_Depth`) in MOM6 currents for their 26-day PLD. Juveniles are partly carried by near-bottom currents, and adults (Re > 10⁵) hold station unless the current exceeds their swimming speed. |
| **Seabed sediments (dbSEABED)** | Gravel, sand, mud and exposed rock (`hard_bottom`) cover from the real dbSEABED Gulf of Mexico grids, regridded to 0.1° (`benthic_habitat.nc`, rebuilt with `fetch_dbseabed("examples/RedSnapper/seabed_fetch.csv")`). Juvenile snapper favour gravel (shell rubble) and rock; shrimp-like benthic crustaceans favour mud. |
| **Benthic structure** | Illustrative coral banks, plus about 1,400 oil and gas platforms and 900 artificial reefs (`structures.csv`) with install and removal dates. Structure and sediments drive attraction, site fidelity, predation refuge and enhanced prey (`benthic_pref.csv`). |
| **Habitat change through time** | Three scenarios share every input except the structure file: baseline, accelerated decommissioning with full removal, and decommissioning as Rigs-to-Reefs plus new reef deployments. |
| **Environment-aware vertical behaviour** | `Z_Reference = bottom`: depth distributions are heights above the sea floor. `Env_Limited_Migration` uses thermal limits (12–33 °C) and an O₂ limit (2 mg L⁻¹), so hypoxia on the Louisiana shelf ("dead zone") excludes snapper in summer. |

## Run it

From the repository root:

```bash
julia --project -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()'   # once (new deps: CodecZlib, JSON)
```

```bash
julia run_scenario.jl examples/RedSnapper                              # baseline
```

```bash
julia run_scenario.jl examples/RedSnapper files_decom_removal.csv      # platforms removed in 2020
```

```bash
julia run_scenario.jl examples/RedSnapper files_decom_reefing.csv      # Rigs-to-Reefs + new reefs
```

```bash
julia --project examples/RedSnapper/compare_scenarios.jl              # summary table + figure
```

Each run covers 2019-01-01 to 2021-12-31 at a 6 h step, about 4,400 steps. The model runs on the GPU automatically when CUDA is available, otherwise on the CPU. The bundled forcing covers 2019 only. Later years reuse the same calendar day of 2019, so all inter-scenario differences come from habitat change. For true interannual forcing, fetch 2019–2021 (below) and point `files.csv` at the new mapping.

Outputs (per scenario, under `results/<scenario>/`):

* `Individual/IndividualResults_<run>_<step>.csv` adds four new columns: `Reynolds`, `StructureAssoc` (the fraction of the school associated with structure), `Vulnerability` (the predation multiplier after refuge) and `ResidenceDays`.
* `Structures/structure_timeline.csv` records active features and mean intensity by type each time the habitat changes.
* Population, fishery and resource outputs are unchanged.

## Scenario design

`data_prep/build_example_structures.py` (seeded) creates:

* `structures.csv` (baseline). Platforms have realistic depths (8–200 m) and a realistic broad pattern (Louisiana/Texas shelf), with install dates from 1960 to 2015. About 30 % were removed before 2019 and about 6 % have scheduled "idle iron" removals in 2019–2021, about 10 % of them reefed. Artificial reefs sit in the Alabama, Mississippi, Florida panhandle and Texas reef areas.
* `structures_decom_removal.csv`: every platform still standing in less than 100 m of water is removed on a date in 2020 (882 platforms).
* `structures_decom_reefing.csv`: the same removal dates, but with `fate = reefed`. The jacket is toppled in place and becomes an `artificial_reef` with half its height (at most 30 m). In addition, 60 new artificial reefs are deployed off Texas and Louisiana on 2020-06-01.

> **Sediment and rock cover are real (dbSEABED); the coral and point features are illustrative.** Coral banks are placed at approximately correct locations (Flower Garden Banks, Stetson Bank, Florida Middle Grounds, Pulley Ridge). Platform and reef positions and dates are random draws that follow the real broad-scale pattern. For research use, replace them with:
> * **Platforms:** export the BOEM Gulf "Platform Structures" table, then run
>   `SwimmingIndividuals.import_boem_platforms("PlatStruc.csv", "structures.csv"; fate="removed")`.
> * **Artificial reefs:** state artificial reef program inventories (AL, MS, LA, TX, FL).
> * **Coral:** a reef map (e.g. NOAA benthic habitat maps), added as a fractional-cover variable in `benthic_habitat.nc` (`fetch_dbseabed` keeps it via `keep_layers`).

## Getting full-resolution or other forcing

```julia
using SwimmingIndividuals
fetch_ocean_data("examples/RedSnapper/ocean_fetch.csv")          # CEFI MOM6, 2019-2021, Julia-native (no login)
fetch_ocean_data("examples/RedSnapper/ocean_fetch_hycom.csv")    # HYCOM GOFS 3.1 via NCSS
fetch_ocean_data("examples/RedSnapper/ocean_fetch_glorys.csv")   # GLORYS12 (needs `copernicusmarine login`)
```

Each call writes a cache NetCDF under `forcing/` and an `ocean_forcing_<source>.csv` mapping. Point the `ocean_forcing` row of `files.csv` at that mapping. Any grid, any cadence and any depth levels are regridded automatically.

## Seabed sediments from dbSEABED

`seabed_fetch.csv` configures `fetch_dbseabed`. It downloads the dbSEABED Gulf of Mexico GeoTIFFs (gravel, sand, mud and exposed-rock percentages, each with a total-uncertainty grid) from CSDMS and caches them in `dbseabed/`. It then box-averages them onto `grid.csv` and writes these layers to `benthic_habitat.nc`:

* `gravel`, `sand`, `mud`: (1 − rock) × each class's share of the sediment, after re-closing the three shares to sum to 1.
* `hard_bottom`: the exposed-rock fraction.
* `*_uncertainty`: dbSEABED uncertainty grids. They are kept for reference and are not used as habitats.

The four habitat classes partition the sea floor, so they sum to about 1 in every cell. Other layers in the file, such as `coral_reef`, are carried over. `data_prep/build_example_seabed.py` is the identical Python pipeline used to build the bundled file.

`data_prep/build_example_forcing.py` documents exactly how the bundled, size-reduced file was produced. It reads byte ranges from the CEFI kerchunk references on AWS, bin-averages to 0.1° and packs values as int16.

## Key parameter choices (traits.csv / benthic_pref.csv)

| Parameter | Value | Basis |
|---|---|---|
| L–W | W(g) = 0.01673 · L(cm)^2.953 | SEDAR 52 |
| M | 0.094 yr⁻¹ | SEDAR 52 |
| L_mat | 300 mm | ~age 2 maturity |
| PLD / larval size | 26 d / 2.5 mm | Rooker et al. 2004; Drass et al. 2000 |
| Spawning | May–Sep, peak Jun–Aug | Porch et al. 2015 |
| Re50, Re_slope | 300, 2 | viscous–inertial transition, Fuiman & Webb 1988 |
| Attraction (adults) | platform 150, artificial reef 120, coral 20, rock 8, gravel 1 | density on vs. off structure (Gallaway et al. 2009; Karnauskas et al. 2017) |
| Attraction (juveniles < 180 mm) | gravel 4, rock 4, sand 0.5, mud 0 (baseline) | age-0 preference for low-relief shell rubble (Szedlmayer & Howe 1997; Patterson et al. 2005; Wells et al. 2008) |
| Site fidelity | 0.97–0.99 day⁻¹ | residence of weeks to months (Topping & Szedlmayer 2011) |
| Refuge | 0.5–0.7 | reduced predation near structure |
| Fisheries | commercial IFQ 3,200 t, 13 in. minimum; recreational 3,350 t, 16 in., Jun–Aug | 2019 regulations (approximate) |

All values are starting points for calibration, not a stock assessment.
