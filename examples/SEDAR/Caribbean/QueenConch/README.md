# Queen Conch (*Aliger gigas*) — Eastern Caribbean (US Caribbean: Puerto Rico & USVI)

Stock assessment: **SEDAR 14 (2007)** (CFMC). Group: invertebrate.

| Input | Value |
|---|---|
| Maximum size / age | 300 mm SL / 30 y |
| Growth (VB) | L∞ 251 mm, K 0.47 yr⁻¹, t₀ 0.0 |
| Length–weight | W(g) = 0.0700 · L(cm)^2.80 |
| Maturity L50 / M | 180 mm / 0.30 yr⁻¹ |
| Depth (optimum) | 0–60 m (2–25) |
| Temperature (optimum; `temp-bottom`) | 22–32 °C (25–30) |
| Spawning (Jan–Dec) | 0 0 0 0.3 0.8 1 1 1 0.8 0.3 0 0 |
| Early life | 0.3 mm, 25 d, drift depth 10 m |
| Habitat (juvenile < 150 mm) | seagrass:20|sand:5 |
| Habitat (adult) | seagrass:10|sand:10|gravel:5 |
| Fisheries | commercial + recreational, harvest rate F = 0.20 yr⁻¹, minimum size 229 mm |

**Sources.** SEDAR 14: M; growth FishBase/SeaLifeBase (St. Croix, St. John; shell length); respiration: generic gastropod scaling (W^0.75, Q10 = 2; ~0.01 mg O2/g/h at 26 C, assumed); shell growth stops at maturity (flared lip); grazes algae and detritus on seagrass and sand. Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 14 (2007) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

11 resource groups: the regional web, edited for this species (guild `conch` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Turf Algae & Detritus |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Cephalopods, Jacks & Barracuda, Lionfish (invasive), Reef Sharks, Reef Invertivores |
| Predators of early life stages only | Clupeids & Sardines, Demersal Forage Fishes |
| Competitors (groups holding the other stocks of its guild) | shared prey only |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Reef Invertivores: queen triggerfish (0.03) t/km² (species_table.csv; total 0.03).

**Diet sources.** Queen conch graze algae and detritus (Stoner 2003); predators include triggerfish, rays and octopus (Jory & Iversen 1983). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every Caribbean stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/Caribbean/QueenConch
```
