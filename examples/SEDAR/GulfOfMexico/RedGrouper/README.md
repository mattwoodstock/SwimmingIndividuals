# Red Grouper (*Epinephelus morio*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 88 (2024)** (GMFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 1250 mm TL / 29 y |
| Growth (VB) | L∞ 800 mm, K 0.131 yr⁻¹, t₀ -0.87 |
| Length–weight | W(g) = 0.0063098 · L(cm)^3.205 |
| Maturity L50 / M | 300 mm / 0.186 yr⁻¹ |
| Depth (optimum) | 5–200 m (25–100) |
| Temperature (optimum; `temp-bottom`) | 12–31 °C (16–26) |
| Spawning (Jan–Dec) | 0 0.3 0.6 1 1 0.5 0 0 0 0 0 0 |
| Early life | 2.0 mm, 35 d, drift depth 10 m |
| Habitat (juvenile < 250 mm) | hard_bottom:5|seagrass:3 |
| Habitat (adult) | hard_bottom:10|coral_reef:10|artificial_reef:15 |
| Fisheries | commercial + recreational, harvest rate F = 0.10 yr⁻¹, minimum size 508 mm |

**Sources.** SEDAR 88: growth (TL), LW refit to TL, M, max age, spawning. Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 88 (2024) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

12 resource groups: the regional web, edited for this species (guild `red_grouper` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Benthic Crustaceans, Demersal Forage Fishes, Cephalopods, Snails & Bivalves |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Amberjack, Groupers, Coastal Sharks, Bottlenose Dolphin |
| Predators of early life stages only | Clupeids (Menhaden-Sardine), Demersal Forage Fishes, Cephalopods |
| Competitors (groups holding the other stocks of its guild) | Groupers |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: Groupers: biomass 0.1 → 0.06 t/km² (the modelled red grouper taken out); added Snails & Bivalves (library).

**Diet sources.** Red grouper: crabs, shrimp, fishes and molluscs (Moe 1969; Weaver 1996). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every GulfOfMexico stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/RedGrouper
```
