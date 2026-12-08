# Yellowedge Grouper (*Hyporthodus flavolimbatus*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 85 (2023)** (GMFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 1150 mm TL / 85 y |
| Growth (VB) | L∞ 1005 mm, K 0.059 yr⁻¹, t₀ -4.75 |
| Length–weight | W(g) = 0.0171 · L(cm)^2.91 |
| Maturity L50 / M | 549 mm / 0.073 yr⁻¹ |
| Depth (optimum) | 60–370 m (120–280) |
| Temperature (optimum; `temp-bottom`) | 8–22 °C (11–18) |
| Spawning (Jan–Dec) | 0 0 0.3 0.6 1 1 1 0.8 0.5 0.2 0 0 |
| Early life | 2.0 mm, 40 d, drift depth 30 m |
| Habitat (juvenile < 300 mm) | hard_bottom:5|mud:1 |
| Habitat (adult) | hard_bottom:10|gravel:2|mud:1 |
| Fisheries | commercial + recreational, harvest rate F = 0.05 yr⁻¹, minimum size 0 mm |

**Sources.** SEDAR 85: growth, LW, L50, M, max age; LW from SEDAR 85 SS inputs (1.71e-5 kg, 2.91). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 85 (2023) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

14 resource groups: the regional web, edited for this species (guild `deep_grouper` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Deep Demersal Fishes, Deep-water Squids, Benthic Crustaceans, Cephalopods, Demersal Forage Fishes |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Amberjack, Groupers, Coastal Sharks, Bottlenose Dolphin, Deep-water Groupers & Tilefishes, Deep-water Squids |
| Predators of early life stages only | Clupeids (Menhaden-Sardine), Demersal Forage Fishes, Cephalopods, Deep Demersal Fishes |
| Competitors (groups holding the other stocks of its guild) | Deep-water Groupers & Tilefishes |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Deep-water Groupers & Tilefishes: golden tilefish (0.005) t/km² (species_table.csv; total 0.005); added Deep Demersal Fishes (library); added Deep-water Squids (library).

**Diet sources.** Yellowedge and snowy grouper, wreckfish: slope fishes, squid and crabs (Bullock & Smith 1991; Wyanski et al. 2000; Sedberry et al. 1999). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every GulfOfMexico stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/YellowedgeGrouper
```
