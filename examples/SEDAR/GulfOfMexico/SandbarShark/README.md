# Sandbar Shark (*Carcharhinus plumbeus*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 54 (2017; Atlantic & Gulf stock)** (NOAA HMS). Group: HMS shark.

| Input | Value |
|---|---|
| Maximum size / age | 1944 mm FL / 31 y |
| Growth (VB) | L∞ 1833 mm, K 0.124 yr⁻¹, t₀ -3.098 |
| Length–weight | W(g) = 0.010885 · L(cm)^3.012 |
| Maturity L50 / M | 1530 mm / 0.117 yr⁻¹ |
| Depth (optimum) | 10–280 m (20–100) |
| Temperature (optimum; `temp-surf`) | 15–32 °C (20–28) |
| Spawning (Jan–Dec) | 0 0 0 0 1 1 0.5 0 0 0 0 0 |
| Early life | 486 mm, 1 d, drift depth 0 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | retention prohibited: bycatch with release mortality only |

**Sources.** SEDAR 54: female growth, LW, L50, adult M, max age (FL). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 54 (2017; Atlantic & Gulf stock) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

12 resource groups: the regional web, edited for this species (guild `benthic_shark` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Demersal Forage Fishes, Benthic Crustaceans, Cephalopods, Clupeids (Menhaden-Sardine) |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Coastal Sharks, Bottlenose Dolphin, Large Sharks |
| Predators of early life stages only | none |
| Competitors (groups holding the other stocks of its guild) | Coastal Sharks |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: Coastal Sharks: biomass 0.005 → 0.002 t/km² (the modelled sandbar shark taken out); added Large Sharks (library).

**Diet sources.** Sandbar and Atlantic sharpnose sharks: demersal fishes, crabs, shrimp and squid (Ellis & Musick 2007; Bethea et al. 2006). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every GulfOfMexico stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/SandbarShark
```
