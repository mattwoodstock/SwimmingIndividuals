## Individual Creation & Reproduction

### 1. Agents

* **`construct_individuals(arch, params, maxN)`** allocates the device `StructArray` of agent fields. These cover position, size, abundance, biomass, energy and gut fullness; prey-search and migration state; and the hydrodynamic and habitat fields `reynolds`, `struct_assoc`, `vulnerability`, `stay_flag` and `residence`.
* **`trait_namedtuple(params)`** stores species traits **by column name** (`p.Name == :Name => column`). Optional columns are passed through and read with `trait_value(p, :Name, sp, default)`. Canonical names are matched case-insensitively.
* **`initialize_individuals(...)`** creates schools until the target biomass (`Biomass` × domain area) is reached. Lengths are lognormal between `Min_Size` and `Max_Size`, and ages are back-calculated. Positions are weighted by the start month's capacity. Depths come from the night distribution (heights above the bottom for `Z_Reference = bottom`), kept above the sea floor.
* **`generate_individuals(...)`** does this for every species.

Agent storage grows automatically (`resize_agent_storage!`), and schools with matching cell, size bin, generation and age are merged up to `School_Size` (`merge_agents!`).

### 2. Resources

* **`initialize_resources(...)`** distributes each group's carrying capacity by habitat capacity and night depth profile.
* **`resource_growth!(model, date)`** applies logistic growth. The monthly rate comes from `growth_seasonality.csv`, and carrying capacity is scaled by relative primary production when ASC or 3D forcing provides it.

### 3. Reproduction

Mature agents accumulate reproductive energy during spawning months (`reproduction.csv`). `calculate_new_offspring_cpu` converts it to eggs (scaled by `Sex_Ratio` and `Hatch_Survival`). Recruitment is modified by temperature (`T_opt`, `T_sd`), local spawner density (`dd_halfsat`) and lognormal variability (`sigma_R`) from `recruitment_env.csv`. Offspring start at `Larval_Size` at the parent's location; with currents they drift as larvae for `Larval_Duration` days.

Source: [`src/create.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/create.jl)
