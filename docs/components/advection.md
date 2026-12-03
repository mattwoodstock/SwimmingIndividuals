## Advection by Currents

`advection.jl` moves **every** alive agent, including pre-recruit larvae (which the behavior module skips), with the local current. The movement is weighted by how hydrodynamically passive the agent is, which depends on body size.

### Formulation

| Quantity | Expression |
|---|---|
| Seawater kinematic viscosity | ν(T) = 1.05 · 1.79×10⁻⁶ / (1 + 0.0337 T + 0.000221 T²) m² s⁻¹ |
| Cruising speed | U = `Swim_velo` × L |
| Reynolds number | Re = U L / ν |
| Passive fraction | w(Re) = 1 / (1 + (Re / `Re50`)^`Re_slope`) |
| Displacement per step | [w + (1 − w) · max(0, 1 − U/\|u\|)] · **u** · Δt |

Low-Re larvae (viscous regime) drift with the flow. High-Re fish hold station (rheotaxis) unless the current exceeds their swimming speed, and then only the excess carries them. With the defaults (`Re50` = 300, `Re_slope` = 2), a 2.5 mm larva (Re ≈ 7) drifts fully; a 50 mm juvenile is mostly carried by a 0.2 m s⁻¹ current; adults over 300 mm are carried only by currents faster than their cruising speed.

### Details

* The current is sampled in the agent's 3D cell, so near-bottom fish experience weaker bottom currents.
* Vertical velocity `w` (positive upward) is applied when present.
* Land cells block movement: agents slide along the coast (x-only or y-only) or stay put.
* Pre-recruit larvae are held at `Larval_Depth` when that trait is set, and drift instead of seeking habitat.
* Agents with a site-fidelity stay flag ([Benthic Habitat](benthic.md)) are sheltered from horizontal advection.
* Every agent's Reynolds number is written to the individual output (`Reynolds`) even without currents.
* Agents are always kept above the sea floor.

### Controls

`params.csv`: `advection` (global on/off). `traits.csv`: `Advection`, `Re50`, `Re_slope` and `Larval_Depth`.

Source: [`src/advection.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/advection.jl)
