# Blueline Tilefish (*Caulolatilus microps*) — US South Atlantic

Stock assessment: **SEDAR 92 (2025)** (SAFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 978 mm TL / 40 y |
| Growth (VB) | L∞ 679 mm, K 0.16 yr⁻¹, t₀ -6.16 |
| Length–weight | W(g) = 0.0178 · L(cm)^2.94 |
| Maturity L50 / M | 305 mm / 0.17 yr⁻¹ |
| Depth (optimum) | 50–300 m (70–235) |
| Temperature (optimum; `temp-bottom`) | 8–22 °C (11–18) |
| Spawning (Jan–Dec) | 0 0.5 1 1 1 1 1 1 1 0.5 0 0 |
| Early life | 2.0 mm, 40 d, drift depth 30 m |
| Habitat (juvenile < 326 mm) | mud:2|sand:1|hard_bottom:2 |
| Habitat (adult) | hard_bottom:5|mud:3|gravel:2 |
| Fisheries | commercial + recreational, harvest rate F = 0.08 yr⁻¹, minimum size 0 mm |

**Sources.** SEDAR 92: growth, LW, L50, M, max age (TL). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 92 (2025) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

15 resource groups: the regional web, edited for this species (guild `tilefish` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Benthic Crustaceans, Snails & Bivalves, Sea Urchins & Echinoderms, Deep Demersal Fishes, Cephalopods |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Amberjack, Groupers, Coastal Sharks, Bottlenose Dolphin, Deep-water Groupers & Tilefishes |
| Predators of early life stages only | Clupeids (Menhaden-Sardine), Demersal Forage Fishes, Cephalopods, Deep Demersal Fishes |
| Competitors (groups holding the other stocks of its guild) | Deep-water Groupers & Tilefishes |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Deep-water Groupers & Tilefishes: snowy grouper (0.003), golden tilefish (0.005), wreckfish (0.003) t/km² (species_table.csv; total 0.011); added Snails & Bivalves (library); added Sea Urchins & Echinoderms (library); added Deep Demersal Fishes (library).

**Diet sources.** Golden and blueline tilefish: crabs, shrimp, molluscs, echinoderms and fishes on the upper slope (Freeman & Turner 1977; Steimle et al. 1999). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every SouthAtlantic stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/BluelineTilefish
```
