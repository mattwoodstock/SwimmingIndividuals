# SwimmingIndividuals.jl: A High-Performance Agent-Based Model for Marine Ecosystems

![SwimmingIndividuals Schematic](images/full_SI_Schematic.png)

**SwimmingIndividuals.jl** is a flexible, high-performance agent-based model (ABM) written in the Julia programming language. It is designed to simulate the life histories, behaviors, and population dynamics of marine organisms interacting with a dynamic environment and human systems like fisheries. The model is built for performance: the same kernels run on NVIDIA GPUs and multi-core CPUs, and the GPU is used automatically whenever CUDA is available, allowing efficient simulation of millions of individual agents.

📘 **User guide:** <https://mattwoodstock.github.io/SwimmingIndividuals.jl> (sources in [`docs/`](docs/)).

---

## Key Features

- **Individual-Based:** Emergent population dynamics arise from the bottom-up decisions of individual agents.
- **Data-Driven Environment:** Initializes complex, time-varying habitats from standard NetCDF, ESRI `.asc` and GeoTIFF files.
- **Detailed Bioenergetics:** A "Wisconsin"-style bioenergetics model governs agent growth, reproduction, and starvation based on energy consumption.
- **Flexible Behavior:** Supports multiple behavioral archetypes, including Diel Vertical Migration (DVM) and the dive cycles of air-breathing animals.
- **Mechanistic Predation:** Combines a high-resolution, agent-on-agent predation model with a background functional response for diffuse predators.
- **Fisheries Impact Module:** Simulates the effects of commercial and recreational fishing with detailed regulations (quotas, seasons, size limits).
- **High-Performance Architecture:** Utilizes Julia's performance features, `KernelAbstractions.jl` and backend-neutral atomics (`Atomix.jl`) to run the same kernels on multi-core CPUs and NVIDIA GPUs, selected automatically.
- **3D Ocean Forcing (new):** Date-indexed NetCDF drivers with full depth structure (temperature, salinity, O₂, currents, ...) at any cadence, regridded automatically from any source grid, with built-in downloaders for NOAA CEFI MOM6, HYCOM, GLORYS and generic OPeNDAP.
- **Reynolds-Number Advection (new):** Agents (including larvae) drift with currents in proportion to how hydrodynamically passive they are, from Re = U·L/ν(T) computed from body size.
- **Benthic Habitat (new):** Gravel, sand, mud and rock (from the dbSEABED sediment database), coral reef, artificial reefs, oil and gas platforms and other habitat, from rasters and point features that can be installed, removed or converted (Rigs-to-Reefs) through time. Habitat drives attraction, site fidelity, predation refuge and enhanced prey.
- **Calibration to Field Data (new):** ABC-SMC with a Gaussian-process emulator fits any trait, fishery, habitat or run parameter to life-history data, survey indices, landings, compositions, spatial and diet patterns, running candidates on local workers/GPUs or as SLURM job arrays (`run_calibration.jl`).
- **Environment-Aware Migration (new):** DVM and dive cycles respect the sea floor and thermal/O₂ limits, can track prey layers, and can forage in transit. Each is a per-species switch, with a global override.

## Figures

`examples/Figures` has R scripts that turn model inputs and outputs into
manuscript-ready figures (vector PDF and 300 dpi PNG). They cover theory,
methods, model set-up, regional results and cross-region capacities, and each
caption cites its sources. Legends and the full reference list are in
[`examples/Figures/FIGURES.md`](examples/Figures/FIGURES.md).

```bash
Rscript examples/Figures/make_figures.R
```

**Bioenergetics by taxon.** Metabolic scaling, thermal sensitivity, assimilation, allocation, molt-step growth and the functional response:

![Figure 1](images/figures/fig01_bioenergetics.png)

**Model schedule.** One time step, with its inputs, the source files for each process, and its outputs:

![Figure 3](images/figures/fig03_schedule.png)

**Model domains.** Bathymetry, dominant benthic habitat and management zones for the Gulf of Mexico, US South Atlantic and US Caribbean:

![Figure 4](images/figures/fig04_domains.png)

**Ocean forcing.** Seasonal surface and bottom temperature and bottom oxygen from the CEFI MOM6-COBALT hindcast:

![Figure 5](images/figures/fig05_forcing.png)

<!-- results-figures -->

---

## Function Reference

The model is organized into several modules, each responsible for a specific part of the simulation logic.

### `model.jl` (Main Script)
This is the primary entry point for the simulation.
- **`setup_and_run_model(files_csv)`**: Reads the manifest, parameters and traits; selects GPU or CPU automatically; builds the environment (3D ocean forcing, ASC rasters or legacy NetCDF) and benthic habitat; creates agents, resources and fisheries; and runs each replicate. `run_scenario.jl` wraps it for the command line.

### `utilities.jl`
Defines the core data structures used throughout the model.
- **`MarineModel`**: The central struct holding the entire state of the simulation.
- **`MarineEnvironment`**: A flexible dictionary-based struct to hold environmental data grids.
- **`MarineSimulation`**: A container that bundles the model state with run-specific parameters.
- **`plankton`, `resource`**: Structs defining the properties of focal species and resource agents.
- **Helper Functions**: Contains mathematical and spatial helpers like `lognormal_params_from_minmax`, `get_cell_id` and `gaussmix`, plus `trait_value` (optional trait columns) and `RUNTIME_FLAGS` (global behaviour switches).

### `create.jl`
Handles the creation and reproduction of all agents.
- **`generate_individuals()`**: Top-level function that creates all focal species agents based on initial biomass targets.
- **`construct_individuals()`**: Defines the `StructArray` that holds all agent data, adding fields for state variables and the spatial index.
- **`initialize_individuals()`**: Populates the agent `StructArray` with individuals until a target biomass is met, assigning properties based on statistical distributions.
- **`initialize_resources()`**: Creates the resource patches as a `StructArray`, distributing their biomass based on habitat capacity.
- **`calculate_new_offspring_cpu()`**: Creates new offspring from parents that have accumulated reproductive energy, with temperature-dependent, density-dependent and stochastic recruitment.
- **`merge_agents!()`**: Consolidates schools that share a cell, size bin and cohort, up to `School_Size`.
- **`trait_namedtuple()`**: Stores species traits by column name, so optional columns can be added freely.

### `environment.jl`
Manages the physical world of the simulation.
- **`generate_environment!()`**: Loads the legacy monthly `environment.nc` (e.g., `temp`, `salinity`, `bathymetry`) onto the CPU/GPU device. Missing values become NaN, and temperature depth levels are matched to the model's depth layers. 3D date-indexed forcing is handled by `ocean_forcing.jl`, and ASC rasters by `asc_environment.jl`.
- **`initial_habitat_capacity()`**: Calculates a 4D `(lon, lat, month, species)` habitat suitability grid by comparing species' environmental preferences (from a CSV) to the environmental data.
- **`individual_temp!()`**: GPU/CPU kernels that find the 3D temperature for every agent based on its grid location.

![The user provides environmental parameters and preferences](images/surface_vars_jan.png)

![The model calculates habitat preferences and temperature-dependent energetics](images/Menhaden_month_5_capacity.png)

### `simulation.jl` & `update.jl`
The engine that drives the model forward in time.
- **`MarineSimulation`**: Defines the simulation object.
- **`runSI(sim::MarineSimulation)`**: The main time-stepping loop. It iterates for the specified number of steps and calls `TimeStep!` at each iteration.
- **`TimeStep!()`**: The master conductor. It orchestrates the precise sequence of events for a single timestep, including updating the environment, calling the agent behavior and energy modules, processing resources, and saving output.

### `behavior.jl`
The "brain" of the agents, dictating their actions.
- **`behavior()`**: The main dispatcher that routes agents to the correct behavioral logic based on their species' archetype (`non_mig`, `dvm_strong`, `dvm_weak`, `pelagic_diver`). Migrating and diving agents can forage in transit (`Forage_In_Transit`).
- **`decision()`**: Determines whether an agent forages based on gut fullness, orchestrates the `calculate_distances_prey!`, `resolve_consumption!`, and `apply_consumption!` sequence, and then moves the agent toward better habitat.

### `movement.jl`
Governs all agent motion.
- **`dvm_action!()` / `dive_action!()`**: GPU/CPU kernels that manage the state machines for Diel Vertical Migration and air-breathing dives. They respect the sea floor, optional temperature and O₂ limits, and optional prey tracking.
- **`movement_toward_habitat!()`**: A CPU-based, multi-threaded function that moves agents toward higher-quality habitat using pathfinding, honoring site fidelity and bottom-referenced depths. It uses a "Gather, Compute, Update" pattern to remain GPU-compliant.
- **`move_resources!()`**: Re-distributes resource biomass at the start of each month based on the new month's habitat capacity, keeping it above the sea floor and applying reef prey subsidies.

![King Mackerel Migration](images/animal_locations.gif)

### `predation.jl`
Handles all foraging and consumption events.
- **`build_spatial_index!()`**: Builds the high-performance spatial index once per timestep, which is critical for fast prey searches.
- **`find_best_prey_kernel!()`**: A high-performance GPU kernel that uses the spatial index to allow each predator to perform an efficient, localized search for the single best prey target in its neighborhood.
- **`resolve_consumption!()`**: A CPU-based "referee" function that resolves conflicts when multiple predators target the same prey, deciding who successfully eats what.
- **`apply_consumption_kernel!()`**: A GPU kernel that takes the results from the referee and applies the state changes (biomass loss, ration gain) to the agents.
- **`resource_predation!()`**: Calculates and applies mortality on agents from diffuse resource predators using a Holling Type II functional response, reduced by structure refuge.

### `mortality.jl`
Removes agents from the simulation.
- **`natural_mortality!()`**: Applies each species' background natural mortality (`M`) to agents.
- **`resource_mortality!()`**: Applies a continuous background mortality rate (`Z`) to all resource groups.

### `fisheries.jl` and `fishery_zones.jl`
Simulates the impact of human fishing activity.
- **Zones and closures**: `fishery_zones` (NetCDF masks) and `fishery_closures` (rules: `closed` or `only`, with date ranges and seasonal months) give each fishery a daily fishable area. These represent reserves, EEZ limits and spawning closures.
- **Release mortality and encounter rate**: optional `DiscardMort_a/_b` (P(death) = a + b × depth) and `Encounter` columns; dead discards are reported per fishery.
- **`load_fisheries()`**: Reads a CSV file to create the `Fishery` objects with their specific regulations.
- **`fishing_kernel!()`**: A GPU kernel that efficiently applies fishing pressure to all agents, checking them against all regulations (season, area, quota, size slot, gear selectivity).

![Can incorporate multiple place-based fisheries with realistic harvest control rules.](images/Cumulative_Catch.png)

### `energy.jl`
The bioenergetics engine that governs agent life history.
- **`energy!()`**: Calculates the full energy budget for every agent based on the "Wisconsin" model (`Consumption = Respiration + Waste + Growth + Reproduction`) with a multi-threaded "Gather, Compute, Update" pass, then handles maturation, spawning and recruitment.

### `analysis.jl`
Processes and saves model output.
- **`timestep_results()`**: The main output function. It gathers data from the device and saves a high-resolution snapshot of all individual agents to a CSV file, and saves aggregated population data (mortality rates, diet compositions) to an HDF5 file.
- **`fishery_results()`**: Saves a summary of the catch and quota status for each fishery to a CSV file.
- **`fishing_mortality_kernel!()` / `starvation_mortality_kernel!()`**: GPU/CPU kernels that convert raw death counts into standard, instantaneous mortality rates.
- **`save_checkpoint()` / `load_checkpoint!()`**: Write and resume restart files.

### `ocean_forcing.jl` (new)
3D, date-indexed NetCDF forcing. Activated by a `files.csv` row `ocean_forcing` that points at a mapping CSV (`variable,file,nc_var,type,scale,offset`).
- **`load_ocean_forcing()`**: Opens the files (glob patterns concatenate multi-file time series) and precomputes NaN-aware horizontal weights (box-average, bilinear, or nearest for curvilinear grids). It also precomputes vertical weights (layer-average or linear) onto the model grid.
- **`update_ocean_forcing!()`**: Each step, picks the bracketing records (`ocean_time_interp = nearest | linear`) and blends them on the device. When the dominant record changes, it recomputes habitat capacity. Dates outside the file range reuse the same calendar day of the nearest year.
- Exposes `"temp"` to the energetics unchanged, plus every 3D variable (`u`, `v`, `w`, `o2`, `salt`, ...) and derived `<var>-surf` and `<var>-bottom` layers, any of which can be used in `envi_pref.csv`.

### `ocean_fetch.jl` (new)
- **`fetch_ocean_data(config.csv)`**: Subsets and caches ocean-model output and writes the matching mapping CSV. Sources:
  - `cefi`: NOAA MOM6. Julia-native byte-range reads, no login.
  - `hycom`: NCSS.
  - `glorys`: the official `copernicusmarine` CLI.
  - `opendap`: any THREDDS/OPeNDAP server.
- **`import_boem_platforms()`**: Converts a BOEM platform export into `structures.csv`.

### `seabed.jl` (new)
- **`fetch_dbseabed(config.csv)`**: Downloads the dbSEABED gridded surficial-sediment products (gravel, sand, mud and exposed-rock percentages, with uncertainty grids) and writes model-grid `gravel`, `sand`, `mud` and `hard_bottom` cover layers. The four layers partition the sea floor, and other layers such as `coral_reef` are preserved.
- **`read_geotiff(path)`**: A dependency-free reader for single-band GeoTIFFs (strips or tiles; uncompressed or Deflate).

### `advection.jl` (new)
- **`advect!()`**: GPU kernel that computes each agent's Reynolds number from length, swimming speed (`Swim_velo`) and temperature-dependent seawater viscosity. It then displaces the agent by `[w(Re) + (1-w)·max(0, 1-U/|u|)]·u·dt`, where `w(Re) = 1/(1+(Re/Re50)^Re_slope)`. Land blocks movement (agents slide along the coast), and vertical `w` is used if available.

### `benthic.jl` (new)
- **`load_benthic()` / `update_benthic!()`**: Builds per-type habitat cover from rasters (`benthic_raster`, e.g. dbSEABED sediments) and dated point features (`structures`), and recomputes it whenever features are installed, removed or reefed. Raster variables named `*_uncertainty` are ignored.
- **`compose_capacities!()`**: Every environment path writes an environment-only base capacity. This function multiplies it by `1 + Σ attraction·intensity`, so structure and environment stay consistent as either changes.
- **`benthic_affiliation!()`**: GPU kernel that sets each agent's structure association, predation vulnerability (refuge), site-fidelity stay flag and residence time. These are size-specific and depend on height above the bottom.
- **`apply_prey_boost!()` / `mask_resources_below_seafloor!()`**: Reef prey subsidy, and keeping resources in wet layers.

### `calibration/` (new submodule `SwimmingIndividuals.Calibration`)
- **`calibrate(config)`**: Adaptive ABC-SMC over parameters addressed as `file:selector:column` (e.g. `traits:Red Snapper:M`), with priors, emulator screening, short pre-calibration runs and replicates. Writes posterior summaries, particles, runnable best-fit scenarios and diagnostic plots.
- **`evaluate_parameters(config, θ)`**: Runs one parameter set against every target (`julia run_calibration.jl <calibration.csv> --check`).
- **Targets:** `length_at_age`, `maturity`, `weight_length`, `max_age`, `natural_mortality`, `index`, `landings`, `discards`, `length_comp`, `age_comp`, `center_of_gravity`, `depth_use`, `habitat_use`, `occupancy`, `diet`.
- **Backends:** `serial`, `local` (Distributed workers, one GPU each) or `slurm` (job arrays). See [Calibration](https://mattwoodstock.github.io/SwimmingIndividuals.jl/components/calibration.html) and the `calibration/` folder of every SEDAR stock example.

### Optional new inputs at a glance

| File / column | Purpose |
|---|---|
| `files.csv`: `ocean_forcing`, `benthic_raster`, `structures`, `benthic_pref` | Enable the new modules (all optional) |
| `params.csv`: `advection`, `migration_perception`, `ocean_time_interp` | Global switches (default 1, 1, nearest) |
| `traits.csv`: `Advection`, `Re50`, `Re_slope`, `Larval_Depth` | Advection per species |
| `traits.csv`: `Z_Reference` (`surface` or `bottom`) | Depth distributions as depth, or as height above the bottom |
| `traits.csv`: `Forage_In_Transit`, `Transit_Forage_Frac`, `Env_Limited_Migration`, `Temp_Min`, `Temp_Max`, `O2_Min`, `Prey_Tracking`, `Prey_Tracking_Window_m` | Perception during DVM and dives |

Traits are read **by column name**. Optional columns can be added or omitted, and a column such as `Max_age` is matched to `Max_Age` case-insensitively.

See `examples/SEDAR/GulfOfMexico/RedSnapper` for a complete example: real MOM6 forcing, larval drift, reef and platform association, and fisheries.

---

## How to Run

1.  **Install Julia** (1.10 or newer).
2.  **Run an example** from the repository root. Install the dependencies once with `julia setup.jl` (rerun it after updates that change `Project.toml`); if you skip it, the first run does it automatically:
    ```bash
    julia run_scenario.jl examples/Mackerel
    julia run_scenario.jl examples/DVM
    julia run_scenario.jl examples/Diver
    julia run_scenario.jl examples/SEDAR/GulfOfMexico/RedSnapper
    ```
    An optional second argument selects another manifest in the same directory, for example `julia run_scenario.jl examples/SEDAR/GulfOfMexico/RedSnapper files_no_closures.csv` after copying and editing `files.csv`.

    | Example | Focus |
    |---|---|
    | `SEDAR/<Region>/<Stock>` | One example per SEDAR-assessed stock: 31 Gulf, 32 South Atlantic and 8 Caribbean (eastern Caribbean domain) examples, incl. HMS sharks, menhaden, red drum, spiny lobster and queen conch. Stocks assessed for both the Gulf and South Atlantic councils have an example in each region; see `examples/SEDAR/STOCKS.md` |
    | `ProtectedSpecies/<Region>/<Species>` | Marine mammals and sea turtles (17 examples: dolphins, sperm and Rice's whales, manatees, five turtle species) showing taxon energetics, diet restriction, grazing and bycatch; see `examples/ProtectedSpecies/STOCKS.md` |
    | `Mackerel`, `DVM`, `Diver` | King mackerel fisheries; diel vertical migration; air-breathing divers (Gulf data shared in `GulfOfMexicoData`) |
3.  **Or run from the Julia REPL:**
    ```julia
    using Pkg; Pkg.activate(".")
    using SwimmingIndividuals
    setup_and_run_model("examples/SEDAR/GulfOfMexico/RedSnapper/files.csv")
    ```
4.  **Build your own scenario** by copying an example directory and editing its inputs (see [Model Inputs](https://mattwoodstock.github.io/SwimmingIndividuals.jl/inputs.html)). Real-world forcing and habitat can be downloaded with `fetch_ocean_data(...)` and `fetch_dbseabed(...)`.

5.  **Example data are downloaded on demand.** Ocean-forcing files are not stored in git. The first run of an example downloads its forcing from NOAA CEFI MOM6 with an R script (`tools/data_prep/get_example_data.R`; needs R with `curl`, `jsonlite` and `ncdf4`) into the example's `forcing/` folder, which git ignores. Run `Rscript tools/data_prep/get_example_data.R` to download everything ahead of time. See [Examples and Example Data](https://mattwoodstock.github.io/SwimmingIndividuals.jl/examples.html).
6.  **Calibrate to field data:**
    ```bash
    julia run_calibration.jl examples/SEDAR/GulfOfMexico/RedSnapper/calibration/calibration.csv --check
    julia run_calibration.jl examples/SEDAR/GulfOfMexico/RedSnapper/calibration/calibration.csv
    ```

### Repository layout

| Path | Contents |
|---|---|
| `src/` | Model source (`calibration/` submodule, `data_manager.jl`, which downloads missing example data) |
| `examples/` | Example scenarios (`SEDAR/` stock examples, `ProtectedSpecies/` mammals and turtles, `Showcase/` multispecies regional runs; shared regional data in `*/data/`) and `Figures/` (R figure scripts) |
| `docs/` | Quarto user guide |
| `tools/data_prep/` | `get_example_data.R` (downloads example ocean forcing) and Python builders for forcing and habitat (`requirements.txt`) |
| `tools/analysis/`, `tools/hpc/` | R post-processing scripts; example SLURM scripts |
| `images/` | Figures used in this README (`images/figures/` is written by `examples/Figures/make_figures.R`) |
| `run_scenario.jl`, `run_calibration.jl` | Entry scripts |

The GPU is used automatically when CUDA is functional; otherwise the model runs on the CPU (start Julia with `-t auto` to use all cores).
