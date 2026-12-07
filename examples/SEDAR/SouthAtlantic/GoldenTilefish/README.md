# Golden Tilefish (*Lopholatilus chamaeleonticeps*) — US South Atlantic

Stock assessment: **SEDAR 89 (2024)** (SAFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 1389 mm TL / 40 y |
| Growth (VB) | L∞ 830 mm, K 0.2048 yr⁻¹, t₀ -0.5 |
| Length–weight | W(g) = 0.00572 · L(cm)^3.159 |
| Maturity L50 / M | 344 mm / 0.135 yr⁻¹ |
| Depth (optimum) | 80–540 m (180–300) |
| Temperature (optimum; `temp-bottom`) | 7–18 °C (9–14) |
| Spawning (Jan–Dec) | 0.3 0.6 1 1 1 1 0.6 0.3 0 0 0 0 |
| Early life | 2.0 mm, 40 d, drift depth 30 m |
| Habitat (juvenile < 333 mm) | mud:4 |
| Habitat (adult) | mud:10 |
| Fisheries | commercial + recreational, harvest rate F = 0.08 yr⁻¹, minimum size 0 mm |

**Sources.** SEDAR 89: growth, M, max age (TL); LW SEDAR 89 (WW = 3.966e-6 TL^3.159, g mm). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 89 (2024) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/GoldenTilefish
```
