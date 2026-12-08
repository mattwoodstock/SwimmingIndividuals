# Cobia (*Rachycentron canadum*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 28 (2013) and 2019 update** (GMFMC). Group: coastal pelagic.

| Input | Value |
|---|---|
| Maximum size / age | 2000 mm FL / 11 y |
| Growth (VB) | L∞ 1281 mm, K 0.42 yr⁻¹, t₀ -0.53 |
| Length–weight | W(g) = 0.00964 · L(cm)^3.03 |
| Maturity L50 / M | 838 mm / 0.38 yr⁻¹ |
| Depth (optimum) | 0–100 m (2–50) |
| Temperature (optimum; `temp-surf`) | 18–32 °C (22–30) |
| Spawning (Jan–Dec) | 0 0 0 0.6 1 1 1 0.8 0.4 0 0 0 |
| Early life | 3.0 mm, 25 d, drift depth 5 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | commercial + recreational, harvest rate F = 0.15 yr⁻¹, minimum size 914 mm |

**Sources.** SEDAR 28: growth, M, max age, A50 2 -> L50; LW from SEDAR 28 SS inputs (9.64e-6 kg, 3.03). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 28 (2013) and 2019 update before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

15 resource groups: the regional web, edited for this species (guild `cobia` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Benthic Crustaceans, Demersal Forage Fishes, Clupeids (Menhaden-Sardine), Cephalopods, Offshore Small Pelagics |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Amberjack, Groupers, Coastal Sharks, Bottlenose Dolphin, Mackerels & Cobia, Dolphinfish & Tunas, Large Sharks |
| Predators of early life stages only | Clupeids (Menhaden-Sardine), Demersal Forage Fishes, Cephalopods, Offshore Small Pelagics |
| Competitors (groups holding the other stocks of its guild) | Mackerels & Cobia |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Mackerels & Cobia: king mackerel (0.02), spanish mackerel (0.05) t/km² (species_table.csv; total 0.07); added Offshore Small Pelagics (library); added Dolphinfish & Tunas (library); added Large Sharks (library).

**Diet sources.** Cobia: crabs (portunids), fishes and squid (Meyer & Franks 1996; Arendt et al. 2001). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every GulfOfMexico stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/Cobia
```
