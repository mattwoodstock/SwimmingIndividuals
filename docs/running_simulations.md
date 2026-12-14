## Running Simulations

### Running an Example

```bash
julia run_scenario.jl examples/Mackerel
julia run_scenario.jl examples/DVM
julia run_scenario.jl examples/Diver
julia run_scenario.jl examples/SEDAR/GulfOfMexico/RedSnapper   # one of 71 SEDAR stock examples
```

Large inputs (ocean forcing) are downloaded automatically the first time an example needs them; see [Examples and Example Data](examples.md).

`run_scenario.jl` activates the project, updates and installs packages if needed, and calls `setup_and_run_model` with `<scenario>/files.csv`. An optional second argument selects another manifest in the same directory (see below).

Progress is printed once per step: date, number of agents, abundance, and each stage (`behave | energy | fish | mort | merge | resources`). Outputs are written every `output_dt` minutes after spin-up.

### Scenarios: Alternative Manifests

Manifests in one directory can share every input except the one under study. To compare management or habitat scenarios for a stock, copy its `files.csv` and change one row, for example:

| Manifest | Changed row | What it tests |
|---|---|---|
| `files_no_closures.csv` | `fishery_closures` → a copy with the seasonal and area closures removed | Value of the closures |
| `files_decom.csv` | `structures` → a copy of `../data/structures.csv` with `removal_date` set for platforms (and `fate = reefed` for Rigs-to-Reefs) | Platform decommissioning vs reefing |
| `files_coral_loss.csv` | `benthic_raster` → a habitat raster with a `time` dimension and reduced `coral_reef` cover after an event | Habitat loss |
| `files_projection.csv` | `ocean_forcing` → a mapping that points at climate-projection forcing | Climate change |

Give each manifest its own `res_dir`, then run, for example, `julia run_scenario.jl examples/SEDAR/GulfOfMexico/RedSnapper files_no_closures.csv`. When a structure's install or removal date passes, the model recomputes habitat capacity and resource redistribution and logs the change to `Structures/structure_timeline.csv`.

---

### `simulation.jl` and `update.jl`

* **`MarineOutputs`** holds the gridded output arrays (mortality by source, consumption by predator and prey size class) as device arrays.
* **`MarineSimulation`** bundles the `MarineModel`, the timestep length (`ΔT`), the number of iterations, the replicate number and the outputs.
* **`runSI(sim)`** calls `TimeStep!` `nts` times, writing checkpoints every `checkpoint_every` steps if requested.

### What Happens Each Timestep

See [The Simulation Timestep](components/timestep.md) for the full ordering.

---

### Outputs

Written under `res_dir`:

| Path | Content |
|---|---|
| `Individual/IndividualResults_<run>_<step>.h5` | One row per agent, stored as one compressed HDF5 dataset per column (`.csv` with `output_format,csv`): species, ID, position (`X`, `Y`, `Z`), `Length`, `Abundance`, `Biomass`, `Biomass_init`, `Fullness`, rations, `Energy`, `Cost`, `Age`, `Generation`, `Reynolds`, `StructureAssoc` (fraction associated with structure), `Vulnerability` (predation multiplier after refuge), `ResidenceDays` and `Mature` |
| `Population/…` (HDF5) | Mortality rates (natural, predation, fishing, other) and diet matrices by size class and cell |
| `Resource/resource_results_<run>_<step>.h5` | Resource biomass density, dataset `BiomassDensity` [lon, lat, depth, resource] (compressed; with `output_format,csv` a sparse CSV of cells above 1e-6) |
| `Fishery/FisheryResults_<run>-<step>.csv` | Catch, effort, quota use, bycatch and dead discards per fishery |
| `Checkpoint/` | Restart files when `checkpoint_every > 0` |
| `MortalityBudget.csv` | With `mortality_budget = 1`: per output interval and species, abundance and the numbers (larvae, post-larval) and biomass removed by natural M, starvation, maximum age, predation by agents, predation by resources and fishing, and recruits added |
| `Structures/structure_timeline.csv` | Active features and mean cover by habitat type at each habitat change |
| `diags/` | Environment and capacity maps when `plt_diags = 1` |

Source: [`src/timestep.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/timestep.jl), [`src/analysis.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/analysis.jl)

### Output formats and memory

Agent and resource snapshots are written as compressed HDF5 by default (typed columns: about one third of the CSV size for agents and one sixth for resources), with exactly the values the model holds. Set `output_format,csv` in `params.csv` for plain-text files instead. In R, `read_table()` in `examples/Figures/R/common.R` reads either format (package `hdf5r`); in Julia, `HDF5.h5open(f -> read(f["Length"]), path)` reads one column. The fishing-mortality accumulator is held in memory only for the (fishery, species) pairs that can catch anything; the `F` dataset in `Population_Results_*.h5` keeps its full [lon, lat, depth, fishery, species, bin] layout. On large grids, `diet_output,total` (or `none`) avoids the spatial diet array, which is usually the largest output in memory.

