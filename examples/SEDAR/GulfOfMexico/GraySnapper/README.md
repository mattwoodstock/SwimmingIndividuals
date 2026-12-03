# Gray Snapper (*Lutjanus griseus*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 75 (2022)** (GMFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 837 mm FL / 28 y |
| Growth (VB) | L∞ 610 mm, K 0.11 yr⁻¹, t₀ -1.47 |
| Length–weight | W(g) = 0.0143 · L(cm)^3.02 |
| Maturity L50 / M | 270 mm / 0.19 yr⁻¹ |
| Depth (optimum) | 0–120 m (5–50) |
| Temperature (optimum; `temp-bottom`) | 14–34 °C (20–30) |
| Spawning (Jan–Dec) | 0 0 0 0 0.5 1 1 1 0.5 0 0 0 |
| Early life | 2.0 mm, 30 d, drift depth 10 m |
| Habitat (juvenile < 188 mm) | seagrass:20|mangrove:30|hard_bottom:3 |
| Habitat (adult) | hard_bottom:8|coral_reef:10|artificial_reef:30|platform:30 |
| Fisheries | commercial + recreational, harvest rate F = 0.12 yr⁻¹, minimum size 239 mm |

**Sources.** SEDAR 75: growth, LW, maturity, max age, spawning; M = 5.4/tmax (Hamel & Cope 2022). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 75 (2022) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every GulfOfMexico stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/GraySnapper
```
