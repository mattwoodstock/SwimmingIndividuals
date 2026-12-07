# Antillean Manatee (*Trichechus manatus manatus*) — Eastern Caribbean (US Caribbean: Puerto Rico & USVI)

Stock: **Puerto Rico**. Status: ESA threatened; MMPA strategic. Group: sirenian.

| Input | Value |
|---|---|
| Maximum size / age | 4000 mm TL / 60 y |
| Size at birth / hatching | 1200 mm |
| Growth (VB) | L∞ 3100 mm, K 0.35 yr⁻¹, t₀ -1.4 |
| Length–weight | W(g) = 0.0327 · L(cm)^2.9 |
| Maturity / M | 2600 mm / 0.03 yr⁻¹ |
| Energetics | MR_type 2: mammal field metabolic rate 60 kcal kg^-0.75 d^-1 |
| Feeding | grazes seagrass at up to 0.09 g/g/day (1500 J/g, egestion 0.5) |
| Dives (day / night) | 1–5 m / 1–5 m; 5 min at depth, 1 min at the surface |
| Depth range (optimum) | 0–20 m (1–5) |
| Temperature (optimum) | 18–34 °C (22–30) |
| Calving season (Jan–Dec) | 0 0 0.3 0.8 1 1 0.8 0.5 0.2 0 0 0 |
| Habitat | seagrass:30|mangrove:10 |
| Human-caused mortality | VesselStrike (1% per year, release mortality 50%); Gillnet (0.2% per year, release mortality 50%) |
| Biomass | 0.0001 t/km² over the domain |

**Sources.** Puerto Rico population ~700 animals (USFWS) at ~400 kg -> ~280 t; FMR_coef 60; grazes seagrass; watercraft and net mortality. Values marked as order-of-magnitude are placeholders for a stock assessment or survey estimate. See `examples/ProtectedSpecies/SOURCES.md` before research use; edit `examples/ProtectedSpecies/species_table.csv` and re-run `python3 examples/ProtectedSpecies/build_examples.py`.

Grid, habitat, food web and ocean forcing are those of the SEDAR Caribbean examples (`examples/SEDAR/Caribbean/data`); forcing is downloaded on first run.

```bash
julia run_scenario.jl examples/ProtectedSpecies/Caribbean/AntilleanManatee
```
