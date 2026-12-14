# Gray Triggerfish (*Balistes capriscus*) — US South Atlantic

Stock assessment: **SEDAR 82 (2024)** (SAFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 700 mm FL / 16 y |
| Growth (VB) | L∞ 441 mm, K 0.356 yr⁻¹, t₀ -0.943 |
| Length–weight | W(g) = 0.0163 · L(cm)^3.084 |
| Maturity L50 / M | 180 mm / 0.38 yr⁻¹ |
| Depth (optimum) | 10–100 m (20–60) |
| Temperature (optimum; `temp-bottom`) | 14–31 °C (18–28) |
| Spawning (Jan–Dec) | 0 0 0 0 0.5 1 1 1 0.3 0 0 0 |
| Early life | 2.0 mm, 120 d, drift depth 1 m |
| Habitat (juvenile < 150 mm) | sand:1|hard_bottom:3 |
| Habitat (adult) | hard_bottom:8|coral_reef:6|artificial_reef:30 |
| Fisheries | commercial + recreational, harvest rate F = 0.15 yr⁻¹, minimum size 305 mm |

**Sources.** SEDAR 82: growth, M, max age; LW FishBase (SE US, n=1170). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 82 (2024) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

14 resource groups: the regional web, edited for this species (guild `invertivore` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Sea Urchins & Echinoderms, Snails & Bivalves, Benthic Crustaceans |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Amberjack, Groupers, Coastal Sharks, Bottlenose Dolphin, Reef Invertivores |
| Predators of early life stages only | Clupeids (Menhaden-Sardine), Demersal Forage Fishes, Cephalopods |
| Competitors (groups holding the other stocks of its guild) | Reef Invertivores |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Reef Invertivores: red porgy (0.02), hogfish (0.02) t/km² (species_table.csv; total 0.04); added Sea Urchins & Echinoderms (library); added Snails & Bivalves (library).

**Diet sources.** Gray and queen triggerfish: urchins, molluscs, crabs and barnacles (Randall 1967; Vose & Nelson 1994; Kurz 1995). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every SouthAtlantic stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/GrayTriggerfish
```
