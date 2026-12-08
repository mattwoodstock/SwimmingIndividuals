# King Mackerel (*Scomberomorus cavalla*) — US South Atlantic

Stock assessment: **SEDAR 38 (2020 update; Atlantic migratory group)** (SAFMC). Group: coastal pelagic.

| Input | Value |
|---|---|
| Maximum size / age | 1730 mm FL / 24 y |
| Growth (VB) | L∞ 1224 mm, K 0.2039 yr⁻¹, t₀ -2.295 |
| Length–weight | W(g) = 0.0073141 · L(cm)^3.009 |
| Maturity L50 / M | 581 mm / 0.174 yr⁻¹ |
| Depth (optimum) | 0–140 m (5–60) |
| Temperature (optimum; `temp-surf`) | 20–31 °C (23–29) |
| Spawning (Jan–Dec) | 0 0 0 0 0.6 1 1 1 0.8 0.2 0 0 |
| Early life | 3.0 mm, 20 d, drift depth 5 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | commercial + recreational, harvest rate F = 0.12 yr⁻¹, minimum size 610 mm |

**Sources.** SEDAR 38: Atlantic female growth, M; LW from Gulf; L50 58.1 cm FL (SEDAR 38 SS inputs). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 38 (2020 update; Atlantic migratory group) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

15 resource groups: the regional web, edited for this species (guild `coastal_pelagic` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Clupeids (Menhaden-Sardine), Offshore Small Pelagics, Cephalopods |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Amberjack, Groupers, Coastal Sharks, Bottlenose Dolphin, Mackerels & Cobia, Dolphinfish & Tunas, Large Sharks |
| Predators of early life stages only | Clupeids (Menhaden-Sardine), Demersal Forage Fishes, Cephalopods, Offshore Small Pelagics |
| Competitors (groups holding the other stocks of its guild) | Mackerels & Cobia |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Mackerels & Cobia: cobia (0.005), spanish mackerel (0.05) t/km² (species_table.csv; total 0.055); added Offshore Small Pelagics (library); added Dolphinfish & Tunas (library); added Large Sharks (library).

**Diet sources.** King and Spanish mackerel: clupeids, scads, anchovies and squid (Naughton & Saloman 1981; Saloman & Naughton 1983); predators and competitors include tunas, dolphinfish and large sharks. Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every SouthAtlantic stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/KingMackerel
```
