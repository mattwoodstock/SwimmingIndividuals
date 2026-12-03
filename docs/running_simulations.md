## Running Simulations

### Running an Example

```bash
julia run_scenario.jl examples/Mackerel
julia run_scenario.jl examples/DVM
julia run_scenario.jl examples/Diver
julia run_scenario.jl examples/RedSnapper
julia run_scenario.jl examples/SouthAtlantic
julia run_scenario.jl examples/FloridaKeys
julia run_scenario.jl examples/USCaribbean
julia run_scenario.jl examples/SEDAR/GulfOfMexico/RedSnapper   # one of 66 SEDAR stock examples
```

Large inputs (ocean forcing) are downloaded automatically the first time an example needs them; see [Examples and Example Data](examples.md).

`run_scenario.jl` activates the project, updates and installs packages if needed, and calls `setup_and_run_model` with `<scenario>/files.csv`. An optional second argument selects another manifest in the same directory (see the scenarios below).

Progress is printed once per step: date, number of agents, abundance, and each stage (`behave | energy | fish | mort | merge | resources`). Outputs are written every `output_dt` minutes after spin-up.

### Scenarios: Habitat Change Through Time

Manifests in one directory can share every input except the one under study. In `examples/RedSnapper`, the three manifests differ only in the `structures` file:

| Manifest | Structures | What happens |
|---|---|---|
| `files.csv` | `structures.csv` | Baseline: platforms and reefs with their install and removal dates |
| `files_decom_removal.csv` | `structures_decom_removal.csv` | All platforms in < 100 m of water removed during 2020 |
| `files_decom_reefing.csv` | `structures_decom_reefing.csv` | Same removals, toppled in place as reefs (Rigs-to-Reefs), plus new reefs on 2020-06-01 |

When a feature's install or removal date passes, the model recomputes habitat capacity and resource redistribution and logs the change to `Structures/structure_timeline.csv`. Afterwards, `examples/RedSnapper/compare_scenarios.jl` summarizes biomass, structure association and residence across scenarios.

Other examples use the same pattern:

| Example | Scenario manifests |
|---|---|
| `SouthAtlantic` | `files_descending_devices.csv` (lower release mortality), `files_expanded_closures.csv` (seasonal shelf bottom closure from 2019) |
| `FloridaKeys` | `files_no_reserves.csv` (no-take reserves removed), `files_coral_loss.csv` (habitat raster with 50 % coral loss from September 2023) |
| `USCaribbean` | `files_no_spawning_closures.csv`, `files_expanded_protection.csv` (year-round aggregation closures, USVI parrotfish moratorium from 2019) |

The same pattern works for any change in inputs, such as fishing regulations, forcing (pointing `ocean_forcing` at a climate-projection mapping), or habitat.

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
| `Structures/structure_timeline.csv` | Active features and mean cover by habitat type at each habitat change |
| `diags/` | Environment and capacity maps when `plt_diags = 1` |

Source: [`src/timestep.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/timestep.jl), [`src/analysis.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/analysis.jl)
