## Utilities

`utilities.jl` defines the core data structures and shared helpers.

| Item | Purpose |
|---|---|
| `MarineModel` | Complete simulation state |
| `MarineEnvironment` | Device arrays of environmental fields and the current month |
| `MarineDepths` | Day and night depth distributions and the grid |
| `plankton`, `individuals` | Agent data (`StructArray`) plus traits (`p`), per species |
| `Fishery`, `Selectivity` | Fishery rules and state |
| `RUNTIME_FLAGS` | Global switches `advection` and `migration_perception` (from `params.csv`) |
| `trait_value(p, name, sp, default)` | Reads optional trait columns, with defaults |
| `get_cell_id`, `get_cell_xyz` | Linear cell indexing for the spatial index |
| `gaussmix` | Draws from the three-component depth mixture |
| `lognormal_params_from_minmax`, `create_size_bin_matrix`, `find_species_size_bin` | Size distributions and output size bins |
| `resize_agent_storage!` | Grows agent storage on the device |
| `haversine`, `ipar_curve` | Great-circle distance and daily light curve |

Source: [`src/utilities.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/utilities.jl)
