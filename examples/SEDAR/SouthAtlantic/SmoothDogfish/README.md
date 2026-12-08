# Smooth Dogfish (*Mustelus canis*) — US South Atlantic

Stock assessment: **SEDAR 39 (2015; Atlantic stock)** (NOAA HMS). Group: HMS shark.

| Input | Value |
|---|---|
| Maximum size / age | 1230 mm FL / 16 y |
| Growth (VB) | L∞ 1108 mm, K 0.29 yr⁻¹, t₀ -1.99 |
| Length–weight | W(g) = 0.0055231 · L(cm)^3.042 |
| Maturity L50 / M | 920 mm / 0.202 yr⁻¹ |
| Depth (optimum) | 0–300 m (10–100) |
| Temperature (optimum; `temp-bottom`) | 8–28 °C (12–22) |
| Spawning (Jan–Dec) | 0 0 0 0 1 0.6 0 0 0 0 0 0 |
| Early life | 246 mm, 1 d, drift depth 0 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | commercial + recreational, harvest rate F = 0.05 yr⁻¹, minimum size 0 mm |

**Sources.** SEDAR 39: female growth, L50, M, max age, pupping (FL); LW FishBase (Atlantic coast, TL->FL). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 39 (2015; Atlantic stock) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

13 resource groups: the regional web, edited for this species (guild `crustacean_shark` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Benthic Crustaceans, Snails & Bivalves, Cephalopods, Demersal Forage Fishes |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Amberjack, Groupers, Coastal Sharks, Bottlenose Dolphin, Large Sharks |
| Predators of early life stages only | none |
| Competitors (groups holding the other stocks of its guild) | Coastal Sharks |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: Coastal Sharks: biomass 0.005 → 0.002 t/km² (the modelled smooth dogfish taken out); added Snails & Bivalves (library); added Large Sharks (library).

**Diet sources.** Bonnethead, smoothhound and smooth dogfish: crabs, shrimp, molluscs (and seagrass, bonnethead) (Cortés et al. 1996; Gelsleichter et al. 1999). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every SouthAtlantic stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/SmoothDogfish
```
