# Golden Tilefish (*Lopholatilus chamaeleonticeps*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 22 (2011)** (GMFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 1389 mm TL / 46 y |
| Growth (VB) | L∞ 830 mm, K 0.13 yr⁻¹, t₀ -2.14 |
| Length–weight | W(g) = 0.0075382 · L(cm)^3.08 |
| Maturity L50 / M | 344 mm / 0.13 yr⁻¹ |
| Depth (optimum) | 80–540 m (200–300) |
| Temperature (optimum; `temp-bottom`) | 7–18 °C (9–14) |
| Spawning (Jan–Dec) | 0.3 0.5 0.8 1 0.8 0.5 0 0 0 0 0 0 |
| Early life | 2.0 mm, 40 d, drift depth 30 m |
| Habitat (juvenile < 333 mm) | mud:4 |
| Habitat (adult) | mud:10 |
| Fisheries | commercial + recreational, harvest rate F = 0.05 yr⁻¹, minimum size 0 mm |

**Sources.** SEDAR 22: growth, LW, L50, M, spawning. Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 22 (2011) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every GulfOfMexico stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/GoldenTilefish
```
