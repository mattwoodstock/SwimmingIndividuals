# Red Porgy (*Pagrus pagrus*) — US South Atlantic

Stock assessment: **SEDAR 60 (2020)** (SAFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 910 mm TL / 25 y |
| Growth (VB) | L∞ 423 mm, K 0.3 yr⁻¹, t₀ -1.47 |
| Length–weight | W(g) = 0.0102 · L(cm)^3.06 |
| Maturity L50 / M | 250 mm / 0.22 yr⁻¹ |
| Depth (optimum) | 20–200 m (30–100) |
| Temperature (optimum; `temp-bottom`) | 12–28 °C (15–24) |
| Spawning (Jan–Dec) | 0.6 1 1 0.6 0 0 0 0 0 0 0 0.3 |
| Early life | 2.0 mm, 35 d, drift depth 20 m |
| Habitat (juvenile < 150 mm) | hard_bottom:3|sand:1 |
| Habitat (adult) | hard_bottom:8|gravel:3|artificial_reef:10 |
| Fisheries | commercial + recreational, harvest rate F = 0.10 yr⁻¹, minimum size 356 mm |

**Sources.** SEDAR 60: growth, M, max age; LW FishBase (NC-SE Florida, n=230). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 60 (2020) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

14 resource groups: the regional web, edited for this species (guild `porgy` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Benthic Crustaceans, Snails & Bivalves, Sea Urchins & Echinoderms, Demersal Forage Fishes |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Amberjack, Groupers, Coastal Sharks, Bottlenose Dolphin |
| Predators of early life stages only | Clupeids (Menhaden-Sardine), Demersal Forage Fishes, Cephalopods, Reef Invertivores |
| Competitors (groups holding the other stocks of its guild) | Reef Invertivores |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Reef Invertivores: gray triggerfish (0.02), hogfish (0.02) t/km² (species_table.csv; total 0.04); added Snails & Bivalves (library); added Sea Urchins & Echinoderms (library).

**Diet sources.** Red porgy: crabs, molluscs, echinoderms and small fishes (Manooch 1977). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every SouthAtlantic stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/RedPorgy
```
