# Gray Triggerfish (*Balistes capriscus*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 43 (2015)** (GMFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 700 mm FL / 15 y |
| Growth (VB) | L∞ 590 mm, K 0.14 yr⁻¹, t₀ -1.66 |
| Length–weight | W(g) = 0.0216 · L(cm)^3.007 |
| Maturity L50 / M | 211 mm / 0.14 yr⁻¹ |
| Depth (optimum) | 10–100 m (20–60) |
| Temperature (optimum; `temp-bottom`) | 14–31 °C (18–28) |
| Spawning (Jan–Dec) | 0 0 0 0 0.5 1 1 1 0.3 0 0 0 |
| Early life | 2.0 mm, 120 d, drift depth 1 m |
| Habitat (juvenile < 150 mm) | sand:1|hard_bottom:3 |
| Habitat (adult) | hard_bottom:8|coral_reef:6|artificial_reef:30|platform:20 |
| Fisheries | commercial + recreational, harvest rate F = 0.15 yr⁻¹, minimum size 381 mm |

**Sources.** SEDAR 43: growth, M, A50 1.5 -> L50; LW SEDAR 43 SS inputs (2.16e-5 kg, 3.007). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 43 (2015) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

14 resource groups: the regional web, edited for this species (guild `invertivore` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Sea Urchins & Echinoderms, Snails & Bivalves, Benthic Crustaceans |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Amberjack, Groupers, Coastal Sharks, Bottlenose Dolphin |
| Predators of early life stages only | Clupeids (Menhaden-Sardine), Demersal Forage Fishes, Cephalopods, Reef Invertivores |
| Competitors (groups holding the other stocks of its guild) | Reef Invertivores |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Reef Invertivores: hogfish (0.02) t/km² (species_table.csv; total 0.02); added Sea Urchins & Echinoderms (library); added Snails & Bivalves (library).

**Diet sources.** Gray and queen triggerfish: urchins, molluscs, crabs and barnacles (Randall 1967; Vose & Nelson 1994; Kurz 1995). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every GulfOfMexico stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/GrayTriggerfish
```
