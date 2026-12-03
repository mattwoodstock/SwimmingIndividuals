## Environmental Factors

The physical environment is built by one of three sources, selected in `files.csv` ([Inputs](../inputs.md#environment-sources)):

| Source | File key | Module |
|---|---|---|
| 3D date-indexed NetCDF (takes precedence) | `ocean_forcing` | [Ocean Forcing](ocean_forcing.md) |
| Monthly ESRI `.asc` rasters | `env_xml`, `env_dir` | `asc_environment.jl` |
| Legacy monthly NetCDF | `environment` | `environment.jl` |

### Legacy NetCDF: `generate_environment!(arch, nc_file, plt_diags, files)`

Loads every non-coordinate variable onto the device. Missing values become NaN. A 4D `temp` (lon, lat, depth, month) is interpolated to the **top of each model layer**, so layer 1 is the surface and the array always has `depthres` layers whatever the file's depth axis. Gaps below the sea floor take the deepest value above, and dry columns take the monthly mean.

### Habitat Capacity: `initial_habitat_capacity(...)`

Evaluates the trapezoidal preferences in `envi_pref.csv` for every species, month and cell (missing or NaN values give zero suitability) and multiplies across variables. The result is the environment-only **base** capacity, which is then combined with benthic habitat ([Benthic Habitat](benthic.md)).

### Agent Temperature: `individual_temp!(model, sp)`

Two kernels look up each agent's temperature in `temp[x, y, z, month]` for its current cell. The temperature drives respiration, gut evacuation and recruitment. With 3D forcing this is the true temperature at the agent's depth.

### Placement: `initial_ind_placement(...)`

Draws initial positions weighted by the capacity of the start month.

Source: [`src/environment.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/environment.jl), [`src/asc_environment.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/asc_environment.jl), [`src/ocean_forcing.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/ocean_forcing.jl)
