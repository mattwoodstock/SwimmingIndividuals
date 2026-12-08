# Dusky Shark (*Carcharhinus obscurus*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 21 (2016 update; Atlantic & Gulf stock)** (NOAA HMS). Group: HMS shark.

| Input | Value |
|---|---|
| Maximum size / age | 4028 mm FL / 40 y |
| Growth (VB) | L∞ 3503 mm, K 0.039 yr⁻¹, t₀ -7.04 |
| Length–weight | W(g) = 0.032415 · L(cm)^2.786 |
| Maturity L50 / M | 2283 mm / 0.066 yr⁻¹ |
| Depth (optimum) | 0–400 m (30–200) |
| Temperature (optimum; `temp-surf`) | 16–31 °C (19–28) |
| Spawning (Jan–Dec) | 0 0 0 0.5 1 1 0.5 0 0 0 0 0 |
| Early life | 738 mm, 1 d, drift depth 0 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | retention prohibited: bycatch with release mortality only |

**Sources.** SEDAR 21 update: growth, LW, M, max age, A50 ~20 -> L50 (FL). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 21 (2016 update; Atlantic & Gulf stock) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

13 resource groups: the regional web, edited for this species (guild `large_shark` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Clupeids (Menhaden-Sardine), Offshore Small Pelagics, Demersal Forage Fishes, Cephalopods, Coastal Sharks |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Coastal Sharks, Bottlenose Dolphin, Large Sharks |
| Predators of early life stages only | none |
| Competitors (groups holding the other stocks of its guild) | Coastal Sharks |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: Coastal Sharks: biomass 0.005 → 0.004 t/km² (the modelled dusky shark taken out); added Offshore Small Pelagics (library); added Large Sharks (library).

**Diet sources.** Dusky shark and scalloped hammerhead: fishes, squid, rays and other sharks (Gelsleichter et al. 1999; Bethea et al. 2011). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every GulfOfMexico stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/DuskyShark
```
