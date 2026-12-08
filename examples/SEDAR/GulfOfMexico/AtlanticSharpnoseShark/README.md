# Atlantic Sharpnose Shark (*Rhizoprionodon terraenovae*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 34 (2013; Gulf stock)** (NOAA HMS). Group: HMS shark.

| Input | Value |
|---|---|
| Maximum size / age | 902 mm FL / 18 y |
| Growth (VB) | L∞ 798 mm, K 0.64 yr⁻¹, t₀ -0.8 |
| Length–weight | W(g) = 0.0049279 · L(cm)^3.107 |
| Maturity L50 / M | 625 mm / 0.30 yr⁻¹ |
| Depth (optimum) | 0–280 m (5–50) |
| Temperature (optimum; `temp-surf`) | 16–32 °C (20–30) |
| Spawning (Jan–Dec) | 0 0 0 0 0.6 1 1 0.3 0 0 0 0 |
| Early life | 287 mm, 1 d, drift depth 0 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | commercial + recreational, harvest rate F = 0.08 yr⁻¹, minimum size 0 mm |

**Sources.** SEDAR 34: Gulf growth, L50, max age (FL); LW FishBase (Atlantic coast, TL->FL). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 34 (2013; Gulf stock) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

12 resource groups: the regional web, edited for this species (guild `benthic_shark` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Demersal Forage Fishes, Benthic Crustaceans, Cephalopods, Clupeids (Menhaden-Sardine) |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Amberjack, Groupers, Coastal Sharks, Bottlenose Dolphin, Large Sharks |
| Predators of early life stages only | none |
| Competitors (groups holding the other stocks of its guild) | Coastal Sharks |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: Coastal Sharks: biomass 0.005 → 0.00125 t/km² (the modelled atlantic sharpnose shark taken out); added Large Sharks (library).

**Diet sources.** Sandbar and Atlantic sharpnose sharks: demersal fishes, crabs, shrimp and squid (Ellis & Musick 2007; Bethea et al. 2006). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every GulfOfMexico stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/AtlanticSharpnoseShark
```
