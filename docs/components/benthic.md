## Benthic Habitat & Structure

`benthic.jl` links animals to bottom habitat: sediments (gravel, sand, mud), rock or hard bottom, coral reef, artificial reefs, oil and gas platforms, wrecks, or any type you define. Point features can be **installed, removed or converted through time**.

### Inputs

* **Rasters** (`benthic_raster`): fractional cover per habitat type on any lon/lat grid. Build sediment and rock layers from dbSEABED with `fetch_dbseabed` ([Data Downloads](data_fetch.md)).
* **Point features** (`structures`): location, height, influence radius, complexity, `install_date`, `removal_date` and a fate on removal (`removed`, or `reefed` to become `reef_type` with `reef_height_m`).
* **Species links** (`benthic_pref`): `attraction`, `fidelity`, `refuge`, `height_band_m`, a size window (`min_length`–`max_length`) and `prey_boost`.

### Habitat Cover

For each type *t*, cover *I*ₜ ∈ [0, 1] is the fraction of a model cell occupied by that habitat. Raster cover is combined with point features as 1 − exp(−Σ π r² · complexity / cell area). The dbSEABED sediment and rock classes partition the sea floor, so they sum to about 1.

### One Parameter, Consistent Mechanisms

`attraction` is the density of a species on a habitat relative to the baseline bottom. Every mechanism follows from it:

| Mechanism | Formulation |
|---|---|
| Habitat capacity (movement, placement) | K = K_env × max(0, 1 + Σ attraction · I) |
| Fraction of a school associated with habitat | f = A / (1 + A), with A = Σ attraction · I over size-appropriate rows, within `height_band_m` of the bottom |
| Site fidelity | P(stay this step) = f · fidelity^(Δt / 1 day); staying agents skip habitat-seeking movement and advection |
| Predation refuge | vulnerability = 1 − refuge · f; scales both agent-on-agent attack success and diffuse predation |
| Enhanced prey (resource rows) | Attraction redistributes resource biomass; `prey_boost` raises carrying capacity: K *= 1 + Σ prey_boost · I |

A negative `attraction` expresses avoidance. Size windows allow ontogenetic shifts. For example, juvenile red snapper favor gravel (shell rubble) while adults favor platforms, reefs and rock.

### Time-Varying Habitat

Each step `update_benthic!` checks which features are active. When the set changes (an installation, a removal, or a Rigs-to-Reefs conversion) it recomputes cover, recomposes habitat capacity, redistributes resources and appends a row to `Structures/structure_timeline.csv`. Raster layers may also carry a time dimension.

### Capacity Composition

Every environment path (legacy NetCDF, ASC, 3D ocean forcing) writes an environment-only **base** capacity. `compose_capacities!` multiplies it by the structure multiplier, so environment and habitat changes never compound.

### Resources and the Sea Floor

`mask_resources_below_seafloor!` moves resource biomass and capacity that a depth profile places below the sea floor into the wet layers of the same water column, preserving column totals.

Source: [`src/benthic.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/benthic.jl), [`src/seabed.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/seabed.jl)
