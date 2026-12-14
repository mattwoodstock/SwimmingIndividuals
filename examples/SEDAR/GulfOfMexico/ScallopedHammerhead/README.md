# Scalloped Hammerhead (*Sphyrna lewini*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 77 (2023; Atlantic & Gulf)** (NOAA HMS). Group: HMS shark.

| Input | Value |
|---|---|
| Maximum size / age | 3034 mm FL / 31 y |
| Growth (VB) | L∞ 2638 mm, K 0.06 yr⁻¹, t₀ -2.97 |
| Length–weight | W(g) = 0.00777 · L(cm)^3.067 |
| Maturity L50 / M | 1875 mm / 0.10 yr⁻¹ |
| Depth (optimum) | 0–500 m (10–200) |
| Temperature (optimum; `temp-surf`) | 18–32 °C (22–29) |
| Spawning (Jan–Dec) | 0 0 0 0 1 1 0.5 0 0 0 0 0 |
| Early life | 333 mm, 1 d, drift depth 0 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | commercial + recreational, harvest rate F = 0.03 yr⁻¹, minimum size 0 mm |

**Sources.** SEDAR 77: Gulf female growth, female L50, max age (FL); LW FishBase (NW Atlantic, n=390). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 77 (2023; Atlantic & Gulf) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

13 resource groups: the regional web, edited for this species (guild `large_shark` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Clupeids (Menhaden-Sardine), Offshore Small Pelagics, Demersal Forage Fishes, Cephalopods, Coastal Sharks |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Coastal Sharks, Bottlenose Dolphin, Large Sharks |
| Predators of early life stages only | Jacks & Amberjack, Groupers |
| Competitors (groups holding the other stocks of its guild) | Coastal Sharks |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: Coastal Sharks: biomass 0.005 → 0.004 t/km² (the modelled scalloped hammerhead taken out); added Offshore Small Pelagics (library); added Large Sharks (library).

**Diet sources.** Dusky shark and scalloped hammerhead: fishes, squid, rays and other sharks (Gelsleichter et al. 1999; Bethea et al. 2011). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every GulfOfMexico stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/ScallopedHammerhead
```
