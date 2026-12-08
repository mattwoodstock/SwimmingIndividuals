# Wreckfish (*Polyprion americanus*) — US South Atlantic

Stock assessment: **SAFMC wreckfish ABC (no SEDAR benchmark)** (SAFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 2100 mm TL / 76 y |
| Growth (VB) | L∞ 1520 mm, K 0.08 yr⁻¹, t₀ -3.73 |
| Length–weight | W(g) = 0.0130 · L(cm)^3.05 |
| Maturity L50 / M | 800 mm / 0.07 yr⁻¹ |
| Depth (optimum) | 300–600 m (450–600) |
| Temperature (optimum; `temp-bottom`) | 5–18 °C (8–14) |
| Spawning (Jan–Dec) | 1 1 1 0.5 0 0 0 0 0 0 0 0.5 |
| Early life | 3.0 mm, 180 d, drift depth 50 m |
| Habitat (juvenile < 400 mm) | none |
| Habitat (adult) | hard_bottom:20|gravel:2 |
| Fisheries | commercial + recreational, harvest rate F = 0.05 yr⁻¹, minimum size 0 mm |

**Sources.** Not assessed through SEDAR; growth FishBase (North Atlantic), M = 5.4/tmax. Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SAFMC wreckfish ABC (no SEDAR benchmark) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

14 resource groups: the regional web, edited for this species (guild `deep_grouper` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Deep Demersal Fishes, Deep-water Squids, Benthic Crustaceans, Cephalopods, Demersal Forage Fishes |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Amberjack, Groupers, Coastal Sharks, Bottlenose Dolphin |
| Predators of early life stages only | Clupeids (Menhaden-Sardine), Demersal Forage Fishes, Cephalopods, Deep-water Groupers & Tilefishes, Deep Demersal Fishes, Deep-water Squids |
| Competitors (groups holding the other stocks of its guild) | Deep-water Groupers & Tilefishes |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Deep-water Groupers & Tilefishes: snowy grouper (0.003), blueline tilefish (0.005), golden tilefish (0.005) t/km² (species_table.csv; total 0.013); added Deep Demersal Fishes (library); added Deep-water Squids (library).

**Diet sources.** Yellowedge and snowy grouper, wreckfish: slope fishes, squid and crabs (Bullock & Smith 1991; Wyanski et al. 2000; Sedberry et al. 1999). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every SouthAtlantic stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/Wreckfish
```
