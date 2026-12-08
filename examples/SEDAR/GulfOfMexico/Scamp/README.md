# Scamp (*Mycteroperca phenax*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 68OA (2022)** (GMFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 1016 mm FL / 34 y |
| Growth (VB) | L∞ 702 mm, K 0.134 yr⁻¹, t₀ -1.762 |
| Length–weight | W(g) = 0.01186 · L(cm)^3.04 |
| Maturity L50 / M | 350 mm / 0.155 yr⁻¹ |
| Depth (optimum) | 20–150 m (40–90) |
| Temperature (optimum; `temp-bottom`) | 12–30 °C (16–26) |
| Spawning (Jan–Dec) | 0 0.3 0.8 1 0.8 0.3 0 0 0 0 0 0 |
| Early life | 2.0 mm, 40 d, drift depth 20 m |
| Habitat (juvenile < 238 mm) | hard_bottom:5|gravel:2 |
| Habitat (adult) | hard_bottom:10|coral_reef:10|artificial_reef:20|platform:15 |
| Fisheries | commercial + recreational, harvest rate F = 0.10 yr⁻¹, minimum size 483 mm |

**Sources.** SEDAR 68OA: growth, LW (gutted), M, max age, spawning; L50 = A50 3.41 y on the growth curve (363.7 mm TL, SEDAR 68). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 68OA (2022) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

11 resource groups: the regional web, edited for this species (guild `shallow_grouper` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Demersal Forage Fishes, Clupeids (Menhaden-Sardine), Cephalopods, Benthic Crustaceans |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Amberjack, Groupers, Coastal Sharks, Bottlenose Dolphin |
| Predators of early life stages only | Clupeids (Menhaden-Sardine), Demersal Forage Fishes, Cephalopods |
| Competitors (groups holding the other stocks of its guild) | Groupers |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: Groupers: biomass 0.1 → 0.09 t/km² (the modelled scamp taken out).

**Diet sources.** Gag, scamp, black grouper and red hind: mainly fishes, with crabs and squid (Randall 1967; Weaver 1996; Mullaney 1994). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every GulfOfMexico stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/Scamp
```
