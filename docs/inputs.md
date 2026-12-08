# Model Inputs

`SwimmingIndividuals.jl` is configured entirely through input files. Each scenario lives in its own directory, for example `examples/Mackerel` or `examples/SEDAR/GulfOfMexico/RedSnapper`. A manifest (`files.csv`) points to every other file. Rows marked *optional* switch on additional processes and can be omitted.

Complete, runnable sets of inputs are in `examples/`:

| Example | Shows |
|---|---|
| `examples/Mackerel` | King mackerel, monthly NetCDF environment, multiple fisheries with dynamic quotas |
| `examples/DVM` | Strong and weak diel vertical migrators on 10 m layers |
| `examples/Diver` | Air-breathing divers (dive / bottom / surface cycle) |
| `examples/SEDAR/<Region>/<Stock>` | One example per SEDAR-assessed stock (Gulf, South Atlantic, Caribbean): 3D MOM6 forcing, currents, mapped habitat, reefs and platforms, fishery zones and closures, calibration targets ([Examples and Example Data](examples.md)) |

All examples use the 3D ocean-forcing and benthic-habitat inputs. Mackerel, DVM and Diver (the manuscript examples) share the Gulf data in `examples/GulfOfMexicoData` (MOM6 forcing, ETOPO bathymetry, dbSEABED habitat). The SEDAR stocks of a region share `examples/SEDAR/<Region>/data`. Every example's data can be rebuilt from public sources with the `data_prep/` scripts and `tools/data_prep/si_prep.py`.

---

## The File Manifest (`files.csv`)

A two-column CSV (`File`, `Destination`). Destinations are relative to `scen_dir`.

| `File` key | Required | Description |
|---|---|---|
| `scen_dir` | yes | Scenario directory (relative to the repository root) |
| `res_dir` | yes | Output directory (created if needed) |
| `focal_trait` | yes | Agent species traits |
| `resource_trait` | yes | Resource group traits |
| `focal_z_dist_day`, `focal_z_dist_night` | yes | Agent depth distributions |
| `resource_z_dist_day`, `resource_z_dist_night` | yes | Resource depth distributions |
| `grid` | yes | Model grid |
| `params` | yes | Run parameters |
| `fisheries` | yes | Fishery definitions (may contain only the header) |
| `envi_pref` | yes | Habitat preference envelopes |
| `reproduction` | yes | Monthly spawning fraction |
| `growth_seasonality` | yes | Monthly multipliers of resource growth |
| `environment` | one of three | Legacy monthly NetCDF environment |
| `env_xml` (+ `env_dir`) | one of three | Time-varying ESRI `.asc` forcing |
| `ocean_forcing` | one of three | 3D date-indexed NetCDF forcing ([Ocean Forcing](components/ocean_forcing.md)); takes precedence |
| `recruitment_env` | optional | Environmental and density-dependent recruitment parameters |
| `benthic_raster` | optional | Habitat cover rasters such as gravel, sand, mud, rock and coral ([Benthic Habitat](components/benthic.md)) |
| `structures` | optional | Dated point features such as platforms and artificial reefs |
| `benthic_pref` | optional | Species links to habitat and structure types |
| `fishery_zones` | optional | Named zone masks (NetCDF), e.g. an EEZ, reserves, spawning sites |
| `fishery_closures` | optional | Rules applying zones to fisheries through time (`closed` / `only`) |

A directory may hold several manifests that share inputs, such as `files_no_closures.csv`. Choose one with the second argument of `run_scenario.jl`.

---

## Main Parameters (`params.csv`)

Columns are `Name,Value[,Description]`. All values are read as text and parsed, so mixed column types are fine.

| Name | Required | Description |
|---|---|---|
| `numspec` | yes | Number of agent (focal) species |
| `numresource` | yes | Number of resource groups |
| `nts` | yes | Number of timesteps, including spin-up |
| `model_dt` | yes | Timestep length (minutes). Use ≤ 360 for diel behavior and current-driven drift |
| `output_dt` | yes | Minutes between saved outputs |
| `spinup` | yes | Minutes of spin-up before outputs are saved |
| `num_foraging_attempts` | yes | Maximum foraging iterations per step |
| `n_iter` | yes | Number of replicate runs |
| `plt_diags` | yes | 1 = write diagnostic maps of environment and capacity |
| `output_size_bins` | optional | Size bins (log-spaced from `Min_Size` to `Max_Size` per species) for every output array: mortality, diet, biomass and abundance (default 10). Outputs only; does not change the dynamics |
| `size_bins` | optional | Size bins used by the dynamics: the resource size spectrum seen by resource predators and the size groups for agent merging (default 10) |
| `start_year`, `start_month`, `start_day` | optional | Calendar date at the end of spin-up (default 2026-01-01) |
| `seed` | optional | RNG seed for reproducible runs |
| `maxN` | optional | Initial agent storage per species (default 500000; it grows automatically) |
| `merge_every` | optional | Merge similar agents every N steps (default 1) |
| `checkpoint_every`, `restart` | optional | Write checkpoints every N steps; resume from one |
| `init_population` | optional | Starting size/age structure: `lognormal` (default) or `equilibrium` (stable age structure under M and von Bertalanffy growth, full reserves, mature fish ready to spawn). See [Population Start-up](components/startup.md) |
| `starvation` | optional | `school` (default: the whole school dies when its reserve is exhausted) or `graded` (only the fraction set by the energy deficit dies) |
| `natural_mortality` | optional | `total` (default: trait `M` applied in full) or `residual` (`M` minus the predation, starvation and max-age mortality the model simulates) |
| `residual_m_floor`, `residual_m_window_days` | optional | Residual mode: minimum applied M as a fraction of `M` (default 0) and averaging window of the explicit mortality (default 30 days) |
| `spinup_biomass` | optional | `none` (default), `rescale` (rescale each species to its `Biomass` at the end of the spin-up) or `nudge` (also every `spinup_nudge_days`, default 30, during the spin-up) |
| `diet_output` | optional | `spatial` (default: diet matrix by cell, depth, species and size; lon × lat × depth × species² × bins² values) or `none` (not recorded; saves memory on large grids) |
| `output_format` | optional | `hdf5` (default: agent and resource snapshots as compressed HDF5 with typed columns) or `csv` (plain text, as in earlier versions) |
| `step_rates` | optional | `calendar` (default: fishing seasons, bag limits, effort and spawning follow the calendar, so results do not depend on `model_dt`; see [Time Step](#time-step-model_dt)) or `legacy` (the earlier per-step rules: one bag limit and one effort unit per species per step, monthly spawning fraction applied every step) |
| `mortality_budget` | optional | N > 0 = write `MortalityBudget.csv` (deaths and births by cause) every N days |
| `advection` | optional | 1 (default) = currents displace agents; 0 = off |
| `migration_perception` | optional | 1 (default) = per-species perception during DVM and dives; 0 = original behavior for all species |
| `ocean_time_interp` | optional | `nearest` (default) or `linear` blending between forcing records |

The computational backend is not a parameter. The model runs on the GPU whenever CUDA is functional and on the CPU otherwise, using the same kernels.

---

## Model Grid (`grid.csv`)

| Name | Description |
|---|---|
| `xllcorner`, `xurcorner` | Western and eastern longitude of the domain |
| `yllcorner`, `yulcorner` | Southern and northern latitude |
| `cellsize` | Cell size (degrees) |
| `lonres`, `latres` | Number of longitude and latitude cells |
| `depthmax`, `depthres` | Maximum depth (m) and number of equal-thickness depth layers |

Every gridded input (NetCDF, `.asc`, GeoTIFF, rasters) is regridded to this grid automatically.

---

## Agent Traits (`focal_trait.csv`)

One row per species. Columns are matched **by name**, so their order does not matter and optional columns may be added or omitted. Names are matched case-insensitively, so `Max_age` is accepted for `Max_Age`.

**Core columns**

| Column | Description |
|---|---|
| `SpeciesLong`, `SpeciesShort` | Names; `SpeciesLong` links all other files |
| `Type` | Behavior: `non_mig`, `dvm_strong`, `dvm_weak`, `pelagic_diver` |
| `Taxa`, `MR_type` | Metabolic type: 1 = fish (default), 2 = marine mammal, 3 = deep-sea, 4 = crustacean, 5 = mollusc, 6 = reptile (sea turtle). Sets the respiration model and the default assimilation, molting and offspring-cost settings (see [Energy](components/energy.md#taxon-specific-bioenergetics)); `Taxa` selects the deep-sea coefficient set |
| `Biomass` | Initial biomass density (g m⁻²) over the domain |
| `Min_Size`, `Max_Size` | Initial length range (mm) and maximum length |
| `LWR_a`, `LWR_b` | Weight (g) = a · L(cm)^b |
| `Swim_velo` | Cruising speed (body lengths s⁻¹); also used for the Reynolds number |
| `Min_Prey`, `Max_Prey` | Prey length as a fraction of predator length |
| `Energy_density` | J g⁻¹ wet weight |
| `Handling_Time`, `Max_Stomach_a`, `Max_Stomach_b` | Feeding: handling time and allometric stomach capacity |
| `Resp_a`, `Resp_b`, `Resp_q`, `Activity_Mult` | Respiration coefficients and active-metabolism multiplier |
| `Sex_Ratio`, `L_mat`, `Hatch_Survival` | Reproduction: female fraction, length at maturity (mm), hatch survival |
| `Larval_Size`, `Larval_Duration` | Size at hatch (mm) and pelagic larval duration (days) |
| `School_Size` | Maximum individuals represented by one agent |
| `Surface_Interval`, `Dive_Interval` | Divers: surface recovery and bottom time (minutes) |
| `Dive_Min_Day`, `Dive_Max_Day`, `Dive_Min_Night`, `Dive_Max_Night` | Divers: dive-depth ranges (m) |
| `Max_Age` | Maximum age (years; default 25) |
| `M` | Background natural mortality (yr⁻¹; default 0) |

**Optional columns (new processes)**

| Column | Default | Description |
|---|---|---|
| `Move_Max_km_day` | 60 | Cap on net horizontal displacement |
| `Z_Reference` | `surface` | `bottom` = depth distributions are heights above the sea floor (demersal species) |
| `Advection` | 1 | 0 = this species is not moved by currents |
| `Re50`, `Re_slope` | 300, 2 | Reynolds number at which drift is 50 % passive, and steepness of the transition |
| `Larval_Depth` | off | Depth (m) at which pre-recruit larvae drift |
| `Forage_In_Transit` | 1 | Feed while migrating or diving |
| `Transit_Forage_Frac` | 0.5 | Fraction of the step available for feeding while in transit |
| `Env_Limited_Migration` | 0 | Stop migrations at temperature or oxygen limits |
| `Temp_Min`, `Temp_Max`, `O2_Min` | off | Limits used by `Env_Limited_Migration` (O₂ in forcing units, e.g. mg L⁻¹) |
| `Prey_Tracking`, `Prey_Tracking_Window_m` | 0, 50 | Steer DVM and dive targets to the most prey-rich layer within ± the window |
| `Linf`, `K`, `t0` | from `Max_Size`, `Max_Age` | von Bertalanffy growth (mm, yr⁻¹, yr) used by `init_population = equilibrium` |
| `Length_CV` | 0.1 | Spread of length at age in the equilibrium start |
| `Init_GSI` | 0.05 | Equilibrium start: gonad energy of mature fish as a fraction of body energy |
| `Diet` | all prey | Prey the species may eat, as resource-group or species names separated by `;`. The size window (`Min_Prey`–`Max_Prey`) still applies |
| `FMR_coef` | 350 | `MR_type` 2: field metabolic rate, kcal kg^-0.75 day^-1 (Kleiber's basal rate is 70) |
| `SDA`, `Egestion`, `Excretion` | by `MR_type` | Fractions of consumption lost to specific dynamic action, faeces and excretion |
| `Molt_Increment`, `Molt_Cost` | 0.08, 0.10 for `MR_type` 4 | Crustaceans: length grows in steps of this fraction (0 = continuous growth); each molt costs this fraction of body energy |
| `Determinate_Growth` | 1 for `MR_type` 5, else 0 | Stop length growth at maturity and put all surplus energy into reproduction |
| `Repro_Mode` | `birth` for `MR_type` 2 and 6, else `broadcast` | `birth`: each offspring costs the energy of an animal of `Larval_Size` (live-bearers, turtles); `broadcast`: offspring are costed as pelagic eggs |
| `Graze_Habitat` | off | Habitat types grazed (`;`-separated names from the benthic raster, e.g. `seagrass;coral_reef`) |
| `Graze_Ration`, `Graze_ED`, `Graze_Half`, `Graze_Band_m` | 0.02, 2500, 0.2, 5 | Grazing: maximum daily intake (g g⁻¹ day⁻¹), forage energy density (J g⁻¹), habitat cover giving half the maximum, and the height above the sea floor within which an agent can graze |

## Resource Traits (`resource_trait.csv`)

| Column | Description |
|---|---|
| `SpeciesLong` | Group name |
| `Min_Size`, `Max_Size` | Length range (mm) |
| `Biomass` | Carrying-capacity density used to scale the domain total |
| `LWR_a`, `LWR_b` | Length–weight relationship |
| `Growth`, `Z` | Annual logistic growth rate and background mortality |
| `Energy_density` | J g⁻¹ |
| `Min_Prey`, `Max_Prey`, `Daily_Ration`, `Handling_Time` | Diffuse predation on agents (0 = not a predator) |

## Depth Distributions (`z_*_distributions_day/night.csv`)

Agent files have one row per species, and resource files one row per group, in trait-file order. Each row is a three-component normal mixture: `mu1..mu3`, `sigma1..sigma3` (m), and weights `lambda1`, `lambda2` (with `lambda3` = 1 − `lambda1` − `lambda2`). For `Z_Reference = bottom` species the values are heights above the sea floor. Resource biomass that would fall below the sea floor is moved into the wet layers of the same water column.

---

## Environmental Preferences (`envi_pref.csv`)

A trapezoidal suitability per variable, multiplied across variables. Rows for species that are not modeled are ignored.

| Column | Description |
|---|---|
| `species` | Name matching `SpeciesLong` |
| `variable` | A 2D environmental layer (see below) |
| `pref_min`, `opt_min`, `opt_max`, `pref_max` | Zero suitability outside `pref_min`–`pref_max` and full suitability inside `opt_min`–`opt_max`, linear in between. Leave all four blank to ignore the row |

Available variable names depend on the environment source:

* **Legacy `environment.nc`:** any 2D or 3D (lon, lat, month) variable in the file, such as `temp-surf`, `salinity` and `bathymetry`.
* **ASC forcing:** the driver names in `environment.xml`, such as `tos`, `tob`, `sos` and `sob`, or their aliases (`temp-surf` → `tos`).
* **3D ocean forcing:** every explicit 2D variable, every derived `<var>-surf` and `<var>-bottom` layer, and `bathymetry`. Aliases are accepted: `salinity` → `salt-surf`, `sst` → `temp-surf`, `tob` → `temp-bottom`, `btm_o2` → `o2-bottom`.

---

## Reproduction, Recruitment and Resource Seasonality

* **`reproduction.csv`:** `Species` plus 12 month columns (`Jan`… or `January`…) giving the fraction of reproductive energy spawned each month. Each step spawns 1 − (1 − f)^(dt / minutes in the month), so the monthly total is f for any time step (f = 1 spawns all reserves every step). The recruitment deviation (`sigma_R`) is drawn once per species and month.
* **`recruitment_env.csv`** (optional): `Species, T_opt, T_sd, sigma_R, dd_halfsat`. These set the thermal window for egg and larval survival, lognormal recruitment variability, and local density dependence (blank = automatic).
* **`growth_seasonality.csv`:** `Species` plus 12 full month names; multipliers of each resource group's growth rate.

---

## Fishery Regulations (`fisheries.csv`)

One row per fishery and species. A file containing only the header disables fishing.

| Column | Description |
|---|---|
| `FisheryName` | Fishery identifier (rows with the same name form one fleet) |
| `Species`, `Role` | Species name and `target` or `bycatch` |
| `SelectivityType` | `logistic` (default), `knife_edge` or `dome_shaped` |
| `L50`, `Slope`, `L50_2`, `Slope_2` | Selectivity parameters (mm) |
| `Quota` | Annual quota (t) |
| `StartDay`, `EndDay` | Open season (day of year) |
| `XMin`, `XMax`, `YMin`, `YMax`, `ZMin`, `ZMax` | Fishing area (degrees) and depth range (m) |
| `SlotMin`, `SlotMax` | Retained size slot (mm) |
| `BagLimit`, `NVessel` | Per-vessel daily bag and number of vessels. The fleet may land `BagLimit × NVessel` fish of each species per open day: steps of a day or more allow that times the open days in the step; shorter steps share one daily bag |
| `QuotaMode`, `HarvestRate`, `QuotaMin`, `QuotaMax`, `Blim`, `Bthr`, `Bref` | Optional biomass-linked quota rule (`rate`) with a hockey-stick harvest control rule |
| `DiscardMort_a`, `DiscardMort_b` | Optional release mortality for fish encountered outside the retained slot: P(death) = a + b × depth (m). Dead discards are logged per fishery |
| `Encounter` | Optional daily probability that a school meets the gear (default 1 = every step). Use values below 1 for fleets that only discard (e.g. closed-season encounters) |

Effort is counted in fishing days: each fishery adds the open (in-season) days of a step once per step in which it fishes, so `CPUE` in the fishery results is catch (t) per fishing day. Seasons, bag limits and encounter rates are applied over the open days of each step (a weekly step with three open days fishes for three days).

### Time Step (`model_dt`)

Rates are stated per day, month or year and scaled to the step: respiration, gut evacuation, natural mortality, resource growth and mortality, movement range, fishing encounter, effort, bag limits and spawning. A run with a weekly step should therefore give the same totals as a daily one, apart from sampling noise and the coarser interactions within a step. Two limits remain. With steps of a day or longer, the time of day never changes, so diel vertical migration and day/night behaviour are not resolved (use steps of 12 h or less for those). Date-aware rules (closures, the month for forcing and spawning) use the date at the start of each step.

### Fishery Zones and Closures (`fishery_zones`, `fishery_closures`)

`fishery_zones` is a NetCDF file with named 2D masks (1 = inside) on any lon/lat grid. `fishery_closures` applies them:

| Column | Description |
|---|---|
| `fishery` | `FisheryName`, or `*` for all fisheries |
| `zone` | A mask name in `fishery_zones` |
| `rule` | `closed` (no fishing inside) or `only` (fishing only inside) |
| `start_date`, `end_date` | `yyyy-mm-dd`; blank = open-ended |
| `months` | Semicolon list for seasonal rules (e.g. `12;1;2`); blank = all months |

All active rules for a fishery are combined. This represents marine reserves, EEZ or jurisdiction limits, seasonal spawning closures, and protections that begin partway through a run.

---

## Environment Sources

### Legacy monthly NetCDF (`environment`)

A file with `lon`, `lat`, `depth` and `time` (12 months). It contains a 4D `temp` (lon, lat, depth, month), a 3D `temp-surf`, any other 2D or 3D variables, and a static `bathymetry` (positive depth). Missing values are allowed. Temperature depth levels are interpolated to the top of each model layer, so `depthres` does not need to match the file.

### Time-varying ASC rasters (`env_xml`, `env_dir`)

Monthly ESRI `.asc` files described by an XML file (see `examples/Mackerel/environment.xml`). If `env_dir` does not exist and an `environment` row is present, the NetCDF is used instead.

### 3D ocean forcing (`ocean_forcing`)

A mapping CSV links model variable names to NetCDF variables:

```text
variable,file,nc_var,type,scale,offset
temp,ocean_forcing_2019.nc,thetao,3d,1,0
u,ocean_forcing_2019.nc,uo,3d,1,0
v,ocean_forcing_2019.nc,vo,3d,1,0
o2-bottom,ocean_forcing_2019.nc,btm_o2,2d,1,0
bathymetry,ocean_forcing_2019.nc,deptho,static,1,0
```

* `file` may be a glob (`hycom/hycom_*.nc`) for a multi-file time series.
* A 2D `temp` (surface temperature only) is accepted and applied to every depth layer.
* Wet model cells that the ocean model treats as land (nearshore, high-resolution bathymetry) are filled from neighboring ocean cells.
* `type` is optional and is inferred from the variable's dimensions if blank.
* `scale` and `offset` convert units.
* Recognized names include `temp`, `salt`, `u`, `v`, `w`, `o2`, `npp` and `chl`; any other name is passed through as a habitat layer.

`fetch_ocean_data` writes these files for you. See [Ocean Forcing](components/ocean_forcing.md) and [Data Downloads](components/data_fetch.md).

---

## Benthic Habitat Inputs

### Habitat rasters (`benthic_raster`)

A NetCDF file with one 2D (lon, lat[, time]) variable per habitat type. Values are the fraction of each cell covered (0–1, or 0–100 %), on any regular or curvilinear lon/lat grid. Variables named `*_uncertainty`, or with the attribute `habitat_layer = 0`, are ignored. `fetch_dbseabed` builds `gravel`, `sand`, `mud` and `hard_bottom` layers from dbSEABED.

### Point features (`structures`)

| Column | Description |
|---|---|
| `id`, `type` | Identifier and habitat type (e.g. `platform`, `artificial_reef`, `shipwreck`) |
| `lon`, `lat` | Location |
| `height_m`, `influence_radius_m`, `complexity` | Vertical relief, radius of the area occupied by associated fish, and relative habitat value |
| `install_date`, `removal_date` | `yyyy-mm-dd`; blank = always present or never removed |
| `fate`, `reef_type`, `reef_height_m` | After removal: `removed`, or `reefed` (Rigs-to-Reefs: becomes `reef_type` with the given height) |

`import_boem_platforms` converts a BOEM platform export into this format.

### Species links (`benthic_pref`)

| Column | Description |
|---|---|
| `species`, `structure_type` | Agent species or resource group, and a raster or point habitat type |
| `attraction` | Density on this habitat relative to the baseline bottom (0 = no preference, negative = avoidance) |
| `fidelity` | Daily probability that an associated agent stays |
| `refuge` | Proportional reduction in predation vulnerability while associated |
| `height_band_m` | Association only within this height above the sea floor |
| `min_length`, `max_length` | Size window (mm) for the row (ontogenetic habitat shifts) |
| `prey_boost` | Resource rows: multiplier on carrying capacity per unit habitat cover |

---

## Data Download Configurations

* **`ocean_fetch*.csv`** (`key,value`) for `fetch_ocean_data`: `source` (`cefi`, `hycom`, `glorys`, `opendap`), bounding box, `depth_max`, dates, `variables`, `output` and `forcing_csv`.
* **`seabed_fetch.csv`** for `fetch_dbseabed`: `region`, `base_url`, `cache_dir`, `grid`, `output`, `keep_layers`, `rock_type` and `min_cover`.

See [Data Downloads](components/data_fetch.md) for every key.
