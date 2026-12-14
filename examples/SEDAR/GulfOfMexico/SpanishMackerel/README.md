# Spanish Mackerel (*Scomberomorus maculatus*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 81 (2023)** (GMFMC). Group: coastal pelagic.

| Input | Value |
|---|---|
| Maximum size / age | 840 mm FL / 11 y |
| Growth (VB) | L∞ 739 mm, K 0.33 yr⁻¹, t₀ -0.99 |
| Length–weight | W(g) = 0.015 · L(cm)^2.862 |
| Maturity L50 / M | 314 mm / 0.38 yr⁻¹ |
| Depth (optimum) | 0–50 m (2–25) |
| Temperature (optimum; `temp-surf`) | 18–32 °C (22–30) |
| Spawning (Jan–Dec) | 0 0 0 0.6 1 0.8 0.8 0.6 0.4 0.1 0 0 |
| Early life | 3.0 mm, 20 d, drift depth 5 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | commercial + recreational, harvest rate F = 0.20 yr⁻¹, minimum size 305 mm |

**Sources.** SEDAR 81: L50, LW, M, max age, spawning; growth FishBase (Gulf & Florida females). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 81 (2023) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

15 resource groups: the regional web, edited for this species (guild `coastal_pelagic` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Clupeids (Menhaden-Sardine), Offshore Small Pelagics, Cephalopods |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Amberjack, Groupers, Coastal Sharks, Bottlenose Dolphin, Mackerels & Cobia, Dolphinfish & Tunas, Large Sharks |
| Predators of early life stages only | Clupeids (Menhaden-Sardine), Demersal Forage Fishes, Cephalopods, Offshore Small Pelagics |
| Competitors (groups holding the other stocks of its guild) | Mackerels & Cobia |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Mackerels & Cobia: cobia (0.005), king mackerel (0.02) t/km² (species_table.csv; total 0.025); added Offshore Small Pelagics (library); added Dolphinfish & Tunas (library); added Large Sharks (library).

**Diet sources.** King and Spanish mackerel: clupeids, scads, anchovies and squid (Naughton & Saloman 1981; Saloman & Naughton 1983); predators and competitors include tunas, dolphinfish and large sharks. Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every GulfOfMexico stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/SpanishMackerel
```
