## Model Setup & Initialization

### Installation

1. Install Julia (1.10 or newer; tested with 1.12).
2. Clone or download the repository and open a terminal in its root folder.
3. Install the dependencies once (and again after pulling an update that changes `Project.toml`). This resolves the pinned environment, installs it, prepares CUDA and precompiles, which takes a few minutes:

```bash
julia setup.jl
```

4. Run a scenario. `run_scenario.jl` only activates the environment (it calls `setup.jl` itself if the package cannot be loaded, e.g. on a fresh cloud machine), so later runs start in seconds:

```bash
julia run_scenario.jl examples/Mackerel
```

A second argument selects an alternative manifest in the same directory:

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/RedSnapper files_no_closures.csv
```

From the Julia REPL, the equivalent is:

```julia
using Pkg; Pkg.activate(".")
using SwimmingIndividuals
setup_and_run_model("examples/SEDAR/GulfOfMexico/RedSnapper/files.csv")
```

**GPU or CPU.** The model uses an NVIDIA GPU automatically whenever CUDA is functional, and otherwise the CPU (multi-threaded; start Julia with `-t auto` to use all cores). There is no setting to change. Every kernel is written with `KernelAbstractions.jl` and uses backend-neutral atomics (`Atomix.jl`), so results do not depend on the backend.

---

### What `setup_and_run_model` Does

1. **Read the manifest** (`files.csv`) and resolve every path relative to `scen_dir`; create `res_dir`.
2. **Read parameters, traits and the grid.** `params.csv` values are read as text and parsed. Traits are stored by column name, so optional columns can be added freely. Runtime switches (`advection`, `migration_perception`, `ocean_time_interp`, `seed`, `merge_every`, checkpointing) are set.
3. **Choose the hardware** (GPU if CUDA works, otherwise CPU).
4. **Build the environment** from the first source configured:
   * `ocean_forcing`: 3D date-indexed NetCDF, regridded to the model grid. A 12-month habitat-capacity climatology is seeded from the start year ([Ocean Forcing](components/ocean_forcing.md)).
   * `env_xml`: monthly ESRI `.asc` rasters (used when its `env_dir` exists).
   * `environment`: the legacy monthly NetCDF.
5. **Compute habitat capacity** (lon × lat × month × species) from `envi_pref.csv`. This environment-only capacity is stored as the *base*.
6. **Load benthic habitat** (if configured): rasters, dated structures and species links. The capacity is then *composed* as base × (1 + Σ attraction × habitat cover) for the start date ([Benthic Habitat](components/benthic.md)).
7. **Create agents and resources** for each replicate (`n_iter`):
   * agents are placed by capacity in the start month, at depths drawn from the night distribution (heights above the bottom for `Z_Reference = bottom`), and kept above the sea floor;
   * resources are distributed by capacity and depth profile, with biomass moved out of layers below the sea floor and reef prey subsidies applied.
8. **Load fisheries,** build the `MarineModel` and outputs, initialize dynamic quotas, optionally load a checkpoint, and call `runSI`.

### Key Objects

* **`MarineModel`:** the complete state: architecture, environment, agents (`individuals`), resource grids, capacities, fisheries, calendar and outputs metadata.
* **`MarineEnvironment`:** a dictionary of device arrays (`"temp"` as lon × lat × depth × month, plus 2D and 3D fields) and the current month index.
* **Agents** are `StructArray`s on the device. Fields include position (`x`, `y`, `z`, `pool_x/y/z`), size, abundance, biomass, energy and gut fullness. They also hold behavior state (`mig_status`, `target_z`, `interval`) and the newer hydrodynamic and habitat fields: `reynolds`, `struct_assoc`, `vulnerability`, `stay_flag` and `residence`.

Module-level settings that are not part of `MarineModel` (so checkpoints keep their layout) are held in small global references: `RUNTIME_CONFIG`, `RUNTIME_FLAGS`, `OCEAN_FORCING`, `ENV_FORCING`, `BENTHIC` and `CAPACITY_BASE`.

Source: [`src/model.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/model.jl)
