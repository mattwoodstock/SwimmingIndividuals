# Kemp's Ridley Sea Turtle (*Lepidochelys kempii*) — Gulf of Mexico (Gulf of America)

Stock: **Global (Gulf and NW Atlantic)**. Status: ESA endangered. Group: sea turtle.

| Input | Value |
|---|---|
| Maximum size / age | 750 mm SCL / 30 y |
| Size at birth / hatching | 44 mm |
| Growth (VB) | L∞ 680 mm, K 0.18 yr⁻¹, t₀ -0.37 |
| Length–weight | W(g) = 0.222 · L(cm)^2.9 |
| Maturity / M | 600 mm / 0.12 yr⁻¹ |
| Energetics | MR_type 6: reptile resting metabolism R = 0.394 · W^0.83 · e^(0.0916 T) (mg O2/day) |
| Feeding | preys on Benthic Crustaceans, Krill & Large Zooplankton, Gelatinous Zooplankton (prey/predator length 0.01–0.7) |
| Dives (day / night) | 5–40 m / 5–30 m; 20 min at depth, 1 min at the surface |
| Depth range (optimum) | 0–200 m (2–50) |
| Temperature (optimum) | 10–33 °C (20–30) |
| Nesting / hatching season (Jan–Dec) | 0 0 0 0.5 1 1 0.5 0 0 0 0 0 |
| Habitat | mud:3|sand:2 |
| Human-caused mortality | ShrimpTrawl (2% per year, release mortality 30%); Gillnet (0.5% per year, release mortality 50%) |
| Biomass | 0.002 t/km² over the domain |

**Sources.** Order-of-magnitude biomass (~2,900 t, flagged); growth and maturity (Avens et al. 2017: maturity ~60 cm SCL at ~12 y); LW fitted to hatchling 17 g and adult 40 kg; nesting Apr-Jul (Tamaulipas, Texas); resting metabolism for reptiles (mass^0.83, Q10 2.5). Values marked as order-of-magnitude are placeholders for a stock assessment or survey estimate. See `examples/ProtectedSpecies/SOURCES.md` before research use; edit `examples/ProtectedSpecies/species_table.csv` and re-run `python3 examples/ProtectedSpecies/build_examples.py`.

Grid, habitat, food web and ocean forcing are those of the SEDAR GulfOfMexico examples (`examples/SEDAR/GulfOfMexico/data`); forcing is downloaded on first run.

```bash
julia run_scenario.jl examples/ProtectedSpecies/GulfOfMexico/KempsRidleySeaTurtle
```
