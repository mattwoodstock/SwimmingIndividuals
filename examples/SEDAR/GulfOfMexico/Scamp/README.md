# Scamp (*Mycteroperca phenax*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 68OA (2022)** (GMFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 1016 mm FL / 34 y |
| Growth (VB) | L∞ 702 mm, K 0.134 yr⁻¹, t₀ -1.762 |
| Length–weight | W(g) = 0.01186 · L(cm)^3.04 |
| Maturity L50 / M | 350 mm / 0.155 yr⁻¹ |
| Depth (optimum) | 20–150 m (40–90) |
| Temperature (optimum; `temp-bottom`) | 12–30 °C (16–26) |
| Spawning (Jan–Dec) | 0 0.3 0.8 1 0.8 0.3 0 0 0 0 0 0 |
| Early life | 2.0 mm, 40 d, drift depth 20 m |
| Habitat (juvenile < 238 mm) | hard_bottom:5|gravel:2 |
| Habitat (adult) | hard_bottom:10|coral_reef:10|artificial_reef:20|platform:15 |
| Fisheries | commercial + recreational, harvest rate F = 0.10 yr⁻¹, minimum size 483 mm |

**Sources.** SEDAR 68OA: growth, LW (gutted), M, max age, spawning; L50 = A50 3.41 y on the growth curve (363.7 mm TL, SEDAR 68). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 68OA (2022) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every GulfOfMexico stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/Scamp
```
