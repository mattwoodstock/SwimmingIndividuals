## Population Start-up

A population that starts far from the state its growth, mortality and food web can sustain changes quickly in the first weeks of a run. The options below remove the causes of that start-up transient and hold the biomass at the value you set. They are all switched on in `params.csv`; the defaults reproduce earlier versions of the model.

| `params.csv` | Values (default first) | What it does |
|---|---|---|
| `init_population` | `lognormal`, `equilibrium` | Starting size and age structure |
| `natural_mortality` | `total`, `residual` | Whether trait `M` also counts predation and starvation the model already simulates |
| `starvation` | `school`, `graded` | Whether an exhausted reserve kills the whole school or part of it |
| `spinup_biomass` | `none`, `rescale`, `nudge` | Return each species to its `Biomass` at (and during) the spin-up |
| `mortality_budget` | `0`, N days | Write deaths and births by cause to `MortalityBudget.csv` |

The SEDAR stock examples use `equilibrium`, `residual`, `graded`, `nudge` and a 1-year spin-up.

### Diagnosing a start-up crash: the mortality budget

With `mortality_budget = N`, every N days `res_dir/MortalityBudget.csv` receives, per species, the abundance and biomass of larvae and post-larval fish, and the numbers removed by each process since the last row: `natural_M`, `starvation`, `max_age`, `pred_agents` (eaten by agents), `pred_resource` (eaten by resource groups), `fishing` (landings and dead discards) and `births`. A third row per species (`biomass_t`) gives the same removals in tonnes. Attribution compares every agent before and after each process call, so the budget is exact, but it costs one host copy of five agent fields per process and is best used for short diagnostic runs.

### Equilibrium start (`init_population = equilibrium`)

The default start draws lengths from a lognormal between `Min_Size` and `Max_Size`. By count, most of those fish are a few centimetres long, a size class that resource predators remove within days. The equilibrium start draws each school's age from the stable age distribution of a constant mortality (numbers ∝ exp(−M·age) from settlement to `Max_Age`). It sets length from the von Bertalanffy curve at that age with lognormal error (`Length_CV`, default 0.1). It also:

* uses the optional traits `Linf`, `K`, `t0` (otherwise L∞ = 0.95 `Max_Size` and K reaching 95 % of L∞ at `Max_Age`);
* starts every school with a full energy reserve;
* gives mature fish gonad energy equal to `Init_GSI` (default 0.05) of body energy, so the first spawning season produces recruits instead of a year-long recruitment gap.

The total biomass still equals `Biomass`.

### Residual natural mortality (`natural_mortality = residual`)

An assessment's M is the total natural mortality, predation included. The model also simulates predation by agents and resource groups, starvation and senescence explicitly, so applying the full M on top of them double counts. In residual mode, the M applied each step is

  M_applied = max(`residual_m_floor` · M, M − Z_explicit)

where Z_explicit is the realized rate of those explicit deaths of post-larval fish, averaged over the last `residual_m_window_days` (default 30). Total natural mortality then stays near M wherever the explicit processes kill less than M.

### Graded starvation (`starvation = graded`)

By default, a school whose reserve falls below zero dies at once, so a brief food shortage can remove thousands of fish in one step. In graded mode the fraction that dies equals the energy deficit relative to the full reserve (20 % of body energy), and the survivors continue with an empty reserve. A school in persistent deficit dies off over about as long as it took to drain its reserve.

### Holding the biomass at its target (`spinup_biomass`)

A spin-up (`spinup`, minutes) lets the size structure, spatial distribution and food web settle. With `rescale`, at the end of the spin-up every school's abundance (and its biomass, energy and gonad reserves) is multiplied by target / current biomass for its species, so outputs start at the `Biomass` you set with the spun-up structure. With `nudge`, the same rescaling also runs every `spinup_nudge_days` during the spin-up, so prey, predators and density dependence settle at the target density rather than at the model's own equilibrium. Each rescaling is logged with its factor. A factor far from 1 means the model's own equilibrium differs from the target; after the spin-up the population will drift towards that equilibrium again. Use the mortality budget to see which process causes it.

### Fisheries: the `Encounter` rate

`Encounter` in `fisheries.csv` is the **daily** probability that a selected school meets a fleet, and its default is 1. With the default, every selected school meets every fleet each day. The year's quota is landed in the first days of January, and undersized fish suffer release mortality (`DiscardMort_a`, `DiscardMort_b`) every day. When a commercial encounter removes the whole school, F × share / 365 per fleet gives an annual fishing mortality near F. The SEDAR examples use this rate, and a bycatch-only fleet uses a rate that gives about 0.03 yr⁻¹ release mortality.

Source: [`src/create.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/create.jl), [`src/diagnostics.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/diagnostics.jl), [`src/spinup.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/spinup.jl), [`src/energy.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/energy.jl)
