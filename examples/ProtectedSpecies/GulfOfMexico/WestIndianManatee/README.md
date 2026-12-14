# West Indian Manatee (*Trichechus manatus latirostris*) — Gulf of Mexico (Gulf of America)

Stock: **Florida**. Status: ESA threatened; MMPA strategic. Group: sirenian.

| Input | Value |
|---|---|
| Maximum size / age | 4000 mm TL / 60 y |
| Size at birth / hatching | 1200 mm |
| Growth (VB) | L∞ 3100 mm, K 0.35 yr⁻¹, t₀ -1.4 |
| Length–weight | W(g) = 0.0327 · L(cm)^2.9 |
| Maturity / M | 2600 mm / 0.03 yr⁻¹ |
| Energetics | MR_type 2: mammal field metabolic rate 60 kcal kg^-0.75 d^-1 |
| Feeding | grazes seagrass at up to 0.09 g/g/day (1500 J/g, egestion 0.5) |
| Dives (day / night) | 1–5 m / 1–5 m; 5 min at depth, 1 min at the surface |
| Depth range (optimum) | 0–20 m (1–5) |
| Temperature (optimum) | 18–34 °C (22–30) |
| Calving season (Jan–Dec) | 0 0 0.3 0.8 1 1 0.8 0.5 0.2 0 0 0 |
| Habitat | seagrass:30|mangrove:10 |
| Human-caused mortality | VesselStrike (1.1% per year, release mortality 50%); Gillnet (0.1% per year, release mortality 50%) |
| Biomass | 0.0015 t/km² over the domain |

**Sources.** Florida manatee: ~55% of ~8,800 animals on the Gulf coast (USFWS) at ~450 kg -> ~2,200 t; low metabolic rate (~25-35% of Kleiber, Irvine 1983: FMR_coef 60); grazes seagrass 4-10% of body mass per day; cold stress below 20 C; watercraft mortality ~1.1%/yr. Values marked as order-of-magnitude are placeholders for a stock assessment or survey estimate. See `examples/ProtectedSpecies/SOURCES.md` before research use; edit `examples/ProtectedSpecies/species_table.csv` and re-run `python3 examples/ProtectedSpecies/build_examples.py`.

## Food web

12 resource groups: the regional web, edited for this species (guild `manatee` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | any group in its prey-size window |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Coastal Sharks, Large Sharks |
| Predators of early life stages only | none |
| Competitors (groups holding the other stocks of its guild) | shared prey only |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Large Sharks (library).

**Diet sources.** Manatees graze seagrass (Graze_Habitat); calves are occasionally taken by large sharks. Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

Grid, habitat, base food web and ocean forcing are those of the SEDAR GulfOfMexico examples (`examples/SEDAR/GulfOfMexico/data`); forcing is downloaded on first run.

```bash
julia run_scenario.jl examples/ProtectedSpecies/GulfOfMexico/WestIndianManatee
```
