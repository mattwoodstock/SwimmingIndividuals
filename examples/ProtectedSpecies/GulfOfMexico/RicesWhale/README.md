# Rice's Whale (*Balaenoptera ricei*) — Gulf of Mexico (Gulf of America)

Stock: **Gulf of Mexico**. Status: ESA endangered; MMPA strategic. Group: cetacean.

| Input | Value |
|---|---|
| Maximum size / age | 12700 mm TL / 60 y |
| Size at birth / hatching | 4000 mm |
| Growth (VB) | L∞ 12000 mm, K 0.2 yr⁻¹, t₀ -2.0 |
| Length–weight | W(g) = 0.0321 · L(cm)^2.84 |
| Maturity / M | 11000 mm / 0.04 yr⁻¹ |
| Energetics | MR_type 2: mammal field metabolic rate 140 kcal kg^-0.75 d^-1 |
| Feeding | preys on Deep Demersal Fishes, Mesopelagic Fishes, Deep-water Squids (prey/predator length 0.002–0.012) |
| Dives (day / night) | 150–350 m / 0–20 m; 10 min at depth, 3 min at the surface |
| Depth range (optimum) | 100–500 m (150–410) |
| Temperature (optimum) | 18–33 °C (22–30) |
| Calving season (Jan–Dec) | 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.05 0.025 0.025 |
| Habitat | none (pelagic) |
| Human-caused mortality | VesselStrike (1% per year, release mortality 50%) |
| Biomass | 0.0004 t/km² over the domain |

**Sources.** NOAA SAR (~51 whales; ~12 t -> ~600 t); near-bottom day feeding at 150-410 m on the De Soto Canyon shelf break (Soldevilla et al. 2017, Kok et al. 2023); growth and LW from Bryde's whale (W(t) = 0.0154 L(m)^2.84); M/SI from SAR. Values marked as order-of-magnitude are placeholders for a stock assessment or survey estimate. See `examples/ProtectedSpecies/SOURCES.md` before research use; edit `examples/ProtectedSpecies/species_table.csv` and re-run `python3 examples/ProtectedSpecies/build_examples.py`.

## Food web

14 resource groups: the regional web, edited for this species (guild `rices_whale` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Deep Demersal Fishes, Mesopelagic Fishes, Deep-water Squids |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | none |
| Predators of early life stages only | none |
| Competitors (groups holding the other stocks of its guild) | shared prey only |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Deep Demersal Fishes (library); added Mesopelagic Fishes (library); added Deep-water Squids (library).

**Diet sources.** Rice's whales forage near the sea floor at 150-410 m on demersal fishes and squid (Soldevilla et al. 2017; Kiszka et al. 2023). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

Grid, habitat, base food web and ocean forcing are those of the SEDAR GulfOfMexico examples (`examples/SEDAR/GulfOfMexico/data`); forcing is downloaded on first run.

```bash
julia run_scenario.jl examples/ProtectedSpecies/GulfOfMexico/RicesWhale
```
