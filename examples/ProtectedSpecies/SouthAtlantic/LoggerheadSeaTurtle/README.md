# Loggerhead Sea Turtle (*Caretta caretta*) — US South Atlantic

Stock: **Northwest Atlantic Ocean DPS**. Status: ESA threatened. Group: sea turtle.

| Input | Value |
|---|---|
| Maximum size / age | 1100 mm SCL / 70 y |
| Size at birth / hatching | 45 mm |
| Growth (VB) | L∞ 950 mm, K 0.07 yr⁻¹, t₀ -0.69 |
| Length–weight | W(g) = 0.28 · L(cm)^2.86 |
| Maturity / M | 870 mm / 0.07 yr⁻¹ |
| Energetics | MR_type 6: reptile resting metabolism R = 0.394 · W^0.83 · e^(0.0916 T) (mg O2/day) |
| Feeding | preys on Benthic Crustaceans, Krill & Large Zooplankton, Gelatinous Zooplankton (prey/predator length 0.01–0.7) |
| Dives (day / night) | 5–80 m / 5–40 m; 25 min at depth, 2 min at the surface |
| Depth range (optimum) | 0–2000 m (10–100) |
| Temperature (optimum) | 10–33 °C (20–29) |
| Nesting / hatching season (Jan–Dec) | 0 0 0 0 0.5 1 1 0.5 0.1 0 0 0 |
| Habitat | hard_bottom:5|sand:2|coral_reef:3 |
| Human-caused mortality | ShrimpTrawl (1% per year, release mortality 30%); PelagicLongline (0.3% per year, release mortality 30%) |
| Biomass | 0.02 t/km² over the domain |

**Sources.** Order-of-magnitude biomass (~19,000 t, flagged; Ceriani et al. 2019); growth Avens et al. 2015; nesting May-Aug (FL-NC beaches); reptile resting metabolism. Values marked as order-of-magnitude are placeholders for a stock assessment or survey estimate. See `examples/ProtectedSpecies/SOURCES.md` before research use; edit `examples/ProtectedSpecies/species_table.csv` and re-run `python3 examples/ProtectedSpecies/build_examples.py`.

Grid, habitat, food web and ocean forcing are those of the SEDAR SouthAtlantic examples (`examples/SEDAR/SouthAtlantic/data`); forcing is downloaded on first run.

```bash
julia run_scenario.jl examples/ProtectedSpecies/SouthAtlantic/LoggerheadSeaTurtle
```
