## 3D Ocean Forcing

`ocean_forcing.jl` drives the model with **date-indexed, depth-resolved** ocean fields from any NetCDF source, such as MOM6, HYCOM, GLORYS, ROMS, NEMO or your own model output. It is enabled by a `files.csv` row `ocean_forcing` that points to a mapping CSV ([Inputs](../inputs.md#environment-sources)).

### What It Provides

| Name in `model.environment.data` | Shape | Use |
|---|---|---|
| `temp` | lon × lat × depth × 12 | Energetics and Reynolds number; the current record is written into the current calendar-month slice |
| `salt`, `o2`, `u`, `v`, `w`, … | lon × lat × depth | Every other 3D variable at the current time |
| `<var>-surf`, `<var>-bottom` | lon × lat | Derived surface layer and deepest wet layer of each 3D variable (unless supplied explicitly, e.g. MOM6 `tob`) |
| explicit 2D variables, `bathymetry` | lon × lat | Habitat preferences, sea-floor depth (positive down, land = 0) |

Every 2D layer can be used as a `variable` in `envi_pref.csv`. For example, red snapper habitat uses `temp-bottom`, `o2-bottom`, `salinity` (an alias for `salt-surf`) and `bathymetry`.

### Regridding (once, at load)

* **Horizontal:** NaN-aware weights from the source grid to the model grid. Model cells that contain source points get a box average (approximately conservative when the source is finer); otherwise bilinear interpolation is used. Curvilinear (2D lon/lat) grids use binning with a nearest-neighbor fallback. Longitudes in 0–360, descending latitudes and unnamed coordinate variables are detected automatically.
* **Vertical:** source levels inside a model layer are averaged; otherwise the layer center is interpolated linearly. Values below the sea floor are filled from the deepest wet layer, so kernels never read NaN.

### Time Handling

* Records of any cadence (hourly, daily, monthly, climatology) and multi-file series (`file` may be a glob) are supported.
* `ocean_time_interp = nearest` uses the closest record; `linear` blends the two bracketing records on the device each step.
* Dates outside the file's range use the same calendar day of the nearest available year, so a single year can drive a multi-year run.
* Bracketing records are uploaded to the device only when they change. Habitat capacity is recomputed whenever the dominant record changes, then combined with benthic habitat (`compose_capacities!`).
* An optional `npp` (or `chl`) 2D variable scales resource carrying capacity relative to its long-term mean, clamped to 0.2–5×.

### Main Functions

* `load_ocean_forcing(config_csv, grid; base_dir, time_interp)`: parses the mapping, reads time axes and builds the regridding weights.
* `bootstrap_environment_from_ocean(...)`: builds the initial environment and a 12-month capacity climatology for the start year.
* `update_ocean_forcing!(model, datetime)`: the per-step refresh, called from `TimeStep!`.
* `bathymetry_depth_cpu(model)` / `bathymetry_device(model)`: sea-floor depth for any environment source, used by movement, advection and the benthic module.

Source: [`src/ocean_forcing.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/ocean_forcing.jl)
