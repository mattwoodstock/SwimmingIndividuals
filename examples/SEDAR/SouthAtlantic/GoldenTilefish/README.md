# Golden Tilefish (*Lopholatilus chamaeleonticeps*) — US South Atlantic

Stock assessment: **SEDAR 89 (2024)** (SAFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 1389 mm TL / 40 y |
| Growth (VB) | L∞ 830 mm, K 0.2048 yr⁻¹, t₀ -0.5 |
| Length–weight | W(g) = 0.00572 · L(cm)^3.159 |
| Maturity L50 / M | 344 mm / 0.135 yr⁻¹ |
| Depth (optimum) | 80–540 m (180–300) |
| Temperature (optimum; `temp-bottom`) | 7–18 °C (9–14) |
| Spawning (Jan–Dec) | 0.3 0.6 1 1 1 1 0.6 0.3 0 0 0 0 |
| Early life | 2.0 mm, 40 d, drift depth 30 m |
| Habitat (juvenile < 333 mm) | mud:4 |
| Habitat (adult) | mud:10 |
| Fisheries | commercial + recreational, harvest rate F = 0.08 yr⁻¹, minimum size 0 mm |

**Sources.** SEDAR 89: growth, M, max age (TL); LW SEDAR 89 (WW = 3.966e-6 TL^3.159, g mm). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 89 (2024) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

15 resource groups: the regional web, edited for this species (guild `tilefish` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Benthic Crustaceans, Snails & Bivalves, Sea Urchins & Echinoderms, Deep Demersal Fishes, Cephalopods |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Amberjack, Groupers, Coastal Sharks, Bottlenose Dolphin, Deep-water Groupers & Tilefishes |
| Predators of early life stages only | Clupeids (Menhaden-Sardine), Demersal Forage Fishes, Cephalopods, Deep Demersal Fishes |
| Competitors (groups holding the other stocks of its guild) | Deep-water Groupers & Tilefishes |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Deep-water Groupers & Tilefishes: snowy grouper (0.003), blueline tilefish (0.005), wreckfish (0.003) t/km² (species_table.csv; total 0.011); added Snails & Bivalves (library); added Sea Urchins & Echinoderms (library); added Deep Demersal Fishes (library).

**Diet sources.** Golden and blueline tilefish: crabs, shrimp, molluscs, echinoderms and fishes on the upper slope (Freeman & Turner 1977; Steimle et al. 1999). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every SouthAtlantic stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/GoldenTilefish
```
