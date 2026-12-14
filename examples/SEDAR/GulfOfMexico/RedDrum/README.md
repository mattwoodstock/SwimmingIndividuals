# Red Drum (*Sciaenops ocellatus*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 49 (2016)** (interstate / council). Group: interstate.

| Input | Value |
|---|---|
| Maximum size / age | 1426 mm FL / 42 y |
| Growth (VB) | L∞ 881 mm, K 0.32 yr⁻¹, t₀ -1.29 |
| Length–weight | W(g) = 0.012112 · L(cm)^3.04 |
| Maturity L50 / M | 644 mm / 0.17 yr⁻¹ |
| Depth (optimum) | 0–70 m (2–30) |
| Temperature (optimum; `temp-bottom`) | 10–33 °C (18–30) |
| Spawning (Jan–Dec) | 0 0 0 0 0 0 0 0.6 1 1 0.3 0 |
| Early life | 2.0 mm, 25 d, drift depth 5 m |
| Habitat (juvenile < 460 mm) | seagrass:10|mangrove:10|sand:1 |
| Habitat (adult) | sand:1|mud:1 |
| Fisheries | commercial + recreational, harvest rate F = 0.05 yr⁻¹, minimum size 420 mm |

**Sources.** SEDAR 49: growth, M, max age. Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 49 (2016) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

12 resource groups: the regional web, edited for this species (guild `drum` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Benthic Crustaceans, Demersal Forage Fishes, Clupeids (Menhaden-Sardine) |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Amberjack, Groupers, Coastal Sharks, Bottlenose Dolphin |
| Predators of early life stages only | Clupeids (Menhaden-Sardine), Demersal Forage Fishes, Cephalopods |
| Competitors (groups holding the other stocks of its guild) | shared prey only |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Snails & Bivalves (library).

**Diet sources.** Red drum: crabs, shrimp and fishes (Scharf & Schlicht 2000). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every GulfOfMexico stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/RedDrum
```
