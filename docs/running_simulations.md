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
| `Individual/IndividualResults_<run>_<step>.csv` | One row per agent: species, ID, position (`X`, `Y`, `Z`), `Length`, `Abundance`, `Biomass`, `Biomass_init`, `Fullness`, rations, `Energy`, `Cost`, `Age`, `Generation`, `Reynolds`, `StructureAssoc` (fraction associated with structure), `Vulnerability` (predation multiplier after refuge), `ResidenceDays` and `Mature` |
| `Population/…` (HDF5) | Mortality rates (natural, predation, fishing, other) and diet matrices by size class and cell |
| `Resource/…` | Resource biomass density by cell and depth |
| `Fishery/FisheryResults_<run>-<step>.csv` | Catch, effort, quota use, bycatch and dead discards per fishery |
| `Checkpoint/` | Restart files when `checkpoint_every > 0` |
| `MortalityBudget.csv` | With `mortality_budget = 1`: per output interval and species, abundance and the numbers (larvae, post-larval) and biomass removed by natural M, starvation, maximum age, predation by agents, predation by resources and fishing, and recruits added |
| `Structures/structure_timeline.csv` | Active features and mean cover by habitat type at each habitat change |
| `diags/` | Environment and capacity maps when `plt_diags = 1` |

Source: [`src/timestep.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/timestep.jl), [`src/analysis.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/analysis.jl)
