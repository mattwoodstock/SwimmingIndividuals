# Sperm Whale (*Physeter macrocephalus*) — Gulf of Mexico (Gulf of America)

Stock: **Northern Gulf of Mexico**. Status: ESA endangered; MMPA strategic. Group: cetacean.

| Input | Value |
|---|---|
| Maximum size / age | 16000 mm TL / 70 y |
| Size at birth / hatching | 4000 mm |
| Growth (VB) | L∞ 11000 mm, K 0.1 yr⁻¹, t₀ -4.5 |
| Length–weight | W(g) = 0.0029 · L(cm)^3.18 |
| Maturity / M | 8800 mm / 0.04 yr⁻¹ |
| Energetics | MR_type 2: mammal field metabolic rate 140 kcal kg^-0.75 d^-1 |
| Feeding | preys on Deep-water Squids, Cephalopods (prey/predator length 0.005–0.1) |
| Dives (day / night) | 300–600 m / 300–600 m; 45 min at depth, 10 min at the surface |
| Depth range (optimum) | 200–4000 m (600–3000) |
| Temperature (optimum) | 15–33 °C (20–30) |
| Calving season (Jan–Dec) | 0.05 0.05 0.05 0.1 0.15 0.2 0.2 0.1 0.05 0.05 0 0 |
| Habitat | none (pelagic) |
| Human-caused mortality | VesselStrike (0.4% per year, release mortality 50%); PelagicLongline (0.2% per year, release mortality 30%) |
| Biomass | 0.012 t/km² over the domain |

**Sources.** NOAA SAR (northern Gulf stock ~1,200 whales; mean mass ~15 t -> ~17,000 t); female-weighted growth (Lockyer 1981); LW W(t) = 0.006648 L(m)^3.18 (Lockyer 1976); dives capped by the 600 m model depth. Values marked as order-of-magnitude are placeholders for a stock assessment or survey estimate. See `examples/ProtectedSpecies/SOURCES.md` before research use; edit `examples/ProtectedSpecies/species_table.csv` and re-run `python3 examples/ProtectedSpecies/build_examples.py`.

## Food web

12 resource groups: the regional web, edited for this species (guild `sperm_whale` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Deep-water Squids, Cephalopods |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | none |
| Predators of early life stages only | none |
| Competitors (groups holding the other stocks of its guild) | shared prey only |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Deep-water Squids (library).

**Diet sources.** Sperm whales feed on mesopelagic and bathypelagic squid at 300-1000 m (Watwood et al. 2006; Clarke 1996). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

Grid, habitat, base food web and ocean forcing are those of the SEDAR GulfOfMexico examples (`examples/SEDAR/GulfOfMexico/data`); forcing is downloaded on first run.

```bash
julia run_scenario.jl examples/ProtectedSpecies/GulfOfMexico/SpermWhale
```
