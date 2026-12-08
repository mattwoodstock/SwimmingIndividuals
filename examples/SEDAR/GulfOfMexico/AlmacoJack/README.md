# Almaco Jack (*Seriola rivoliana*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 49 (2016)** (GMFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 1600 mm FL / 10 y |
| Growth (VB) | L∞ 900 mm, K 0.30 yr⁻¹, t₀ -0.8 |
| Length–weight | W(g) = 0.0170 · L(cm)^2.92 |
| Maturity L50 / M | 500 mm / 0.30 yr⁻¹ |
| Depth (optimum) | 15–250 m (30–100) |
| Temperature (optimum; `temp-bottom`) | 14–32 °C (18–28) |
| Spawning (Jan–Dec) | 0 0 0.3 0.6 1 1 1 0.8 0.6 0.3 0 0 |
| Early life | 3.0 mm, 30 d, drift depth 5 m |
| Habitat (juvenile < 250 mm) | none |
| Habitat (adult) | hard_bottom:5|artificial_reef:30|platform:50 |
| Fisheries | commercial + recreational, harvest rate F = 0.12 yr⁻¹, minimum size 0 mm |

**Sources.** SEDAR 49 has no life-history studies; values from FishBase and congeners (unchanged). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 49 (2016) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

12 resource groups: the regional web, edited for this species (guild `jack` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Demersal Forage Fishes, Clupeids (Menhaden-Sardine), Offshore Small Pelagics, Cephalopods, Benthic Crustaceans |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Amberjack, Groupers, Coastal Sharks, Bottlenose Dolphin |
| Predators of early life stages only | Clupeids (Menhaden-Sardine), Demersal Forage Fishes, Cephalopods, Offshore Small Pelagics |
| Competitors (groups holding the other stocks of its guild) | Jacks & Amberjack |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: Jacks & Amberjack: biomass 0.15 → 0.14 t/km² (the modelled almaco jack taken out); added Offshore Small Pelagics (library).

**Diet sources.** Greater amberjack and almaco jack: fishes, squid and crustaceans (Manooch & Haimovici 1983). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every GulfOfMexico stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/AlmacoJack
```
