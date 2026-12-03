## The Simulation Timestep

`TimeStep!(sim)` advances the model one step of `model_dt` minutes:

1. **Clock.** Advance time of day and the calendar (start date set by `start_year`, `start_month` and `start_day`; spin-up counts back from it).
2. **Environment.**
    * 3D ocean forcing: `update_ocean_forcing!` refreshes T, S, O₂ and currents, and the habitat capacity when the forcing record changes.
    * Benthic habitat: `update_benthic!` applies installations, removals and Rigs-to-Reefs conversions.
    * On a new month: `move_resources!`, and ASC forcing refresh (`update_environment_from_asc!`).
    * At dawn and dusk: resource vertical migration.
3. **Physics and habitat for all agents** (including larvae): `benthic_affiliation!` (association, refuge, site-fidelity flags), then `advect!` (Reynolds-weighted drift).
4. **Spatial index** for prey search (`build_spatial_index!`).
5. **Annual and daily resets** (fishery quotas and catch, dynamic quotas, birth counters).
6. **Per species, for agents past their larval stage:**
    * `behavior`: migration and dives, foraging, movement;
    * `individual_temp!`, then `energy!`: bioenergetics, growth, maturation, reproduction and recruitment;
    * `fishing!`;
    * `natural_mortality!`;
    * agent merging every `merge_every` steps;
    * then age is incremented for all agents.
7. **Resources:** diffuse predation on agents (scaled by refuge), resource mortality, and logistic growth (scaled by NPP where available).
8. **Outputs** every `output_dt` minutes after spin-up; checkpoints every `checkpoint_every` steps.
9. **Reset** per-step accumulators (rations, active time).

Source: [`src/timestep.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/timestep.jl)
