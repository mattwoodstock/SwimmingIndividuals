# Queen Triggerfish (*Balistes vetula*) — Eastern Caribbean (US Caribbean: Puerto Rico & USVI)

Stock assessment: **SEDAR 80 (2022)** (CFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 600 mm FL / 23 y |
| Growth (VB) | L∞ 430 mm, K 0.15 yr⁻¹, t₀ -0.585 |
| Length–weight | W(g) = 0.02897 · L(cm)^2.86 |
| Maturity L50 / M | 212 mm / 0.18 yr⁻¹ |
| Depth (optimum) | 2–100 m (5–40) |
| Temperature (optimum; `temp-bottom`) | 20–32 °C (24–29) |
| Spawning (Jan–Dec) | 0 0 0 0 0.3 1 1 1 0.6 0 0 0 |
| Early life | 2.0 mm, 60 d, drift depth 1 m |
| Habitat (juvenile < 120 mm) | seagrass:5|hard_bottom:5 |
| Habitat (adult) | coral_reef:15|hard_bottom:8 |
| Fisheries | commercial + recreational, harvest rate F = 0.15 yr⁻¹, minimum size 0 mm |

**Sources.** SEDAR 80: growth, M, max age, L50; LW FishBase (US Caribbean 2013-2023, n=1457). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 80 (2022) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

12 resource groups: the regional web, edited for this species (guild `invertivore` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Sea Urchins & Echinoderms, Snails & Bivalves, Benthic Crustaceans |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Barracuda, Lionfish (invasive), Reef Sharks |
| Predators of early life stages only | Clupeids & Sardines, Demersal Forage Fishes, Cephalopods |
| Competitors (groups holding the other stocks of its guild) | shared prey only |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Sea Urchins & Echinoderms (library); added Snails & Bivalves (library).

**Diet sources.** Gray and queen triggerfish: urchins, molluscs, crabs and barnacles (Randall 1967; Vose & Nelson 1994; Kurz 1995). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every Caribbean stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/Caribbean/QueenTriggerfish
```
