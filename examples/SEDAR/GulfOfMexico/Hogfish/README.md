# Hogfish (*Lachnolaimus maximus*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 94 (2025; West Florida Shelf stock)** (GMFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 910 mm FL / 23 y |
| Growth (VB) | L∞ 823 mm, K 0.112 yr⁻¹, t₀ -0.954 |
| Length–weight | W(g) = 0.025511 · L(cm)^2.927 |
| Maturity L50 / M | 168 mm / 0.235 yr⁻¹ |
| Depth (optimum) | 2–60 m (5–30) |
| Temperature (optimum; `temp-bottom`) | 14–32 °C (19–29) |
| Spawning (Jan–Dec) | 1 1 1 0.6 0.2 0 0 0 0 0 0.2 0.6 |
| Early life | 2.0 mm, 30 d, drift depth 10 m |
| Habitat (juvenile < 150 mm) | seagrass:10|hard_bottom:3 |
| Habitat (adult) | hard_bottom:10|coral_reef:10|seagrass:2 |
| Fisheries | commercial + recreational, harvest rate F = 0.10 yr⁻¹, minimum size 356 mm |

**Sources.** SEDAR 94 (West Florida Shelf stock): growth, LW, M, max age, female A50 -> L50. Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 94 (2025; West Florida Shelf stock) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

14 resource groups: the regional web, edited for this species (guild `hogfish` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Snails & Bivalves, Benthic Crustaceans, Sea Urchins & Echinoderms |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Amberjack, Groupers, Coastal Sharks, Bottlenose Dolphin |
| Predators of early life stages only | Clupeids (Menhaden-Sardine), Demersal Forage Fishes, Cephalopods, Reef Invertivores |
| Competitors (groups holding the other stocks of its guild) | Reef Invertivores |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Reef Invertivores: gray triggerfish (0.03) t/km² (species_table.csv; total 0.03); added Snails & Bivalves (library); added Sea Urchins & Echinoderms (library).

**Diet sources.** Hogfish: bivalves, gastropods, crabs and urchins (Randall 1967; McBride & Johnson 2007). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every GulfOfMexico stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/Hogfish
```
