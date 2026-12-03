# Black Sea Bass (*Centropristis striata*) — US South Atlantic

Stock assessment: **SEDAR 76 (2023)** (SAFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 600 mm TL / 11 y |
| Growth (VB) | L∞ 480 mm, K 0.183 yr⁻¹, t₀ -0.94 |
| Length–weight | W(g) = 0.0199 · L(cm)^2.9 |
| Maturity L50 / M | 150 mm / 0.375 yr⁻¹ |
| Depth (optimum) | 2–120 m (10–60) |
| Temperature (optimum; `temp-bottom`) | 7–30 °C (11–24) |
| Spawning (Jan–Dec) | 0.3 0.7 1 0.8 0.4 0.1 0 0 0 0 0 0.1 |
| Early life | 2.0 mm, 35 d, drift depth 15 m |
| Habitat (juvenile < 120 mm) | hard_bottom:5|gravel:3|sand:0.5 |
| Habitat (adult) | hard_bottom:10|artificial_reef:30|gravel:2 |
| Fisheries | commercial + recreational, harvest rate F = 0.20 yr⁻¹, minimum size 330 mm |

**Sources.** SEDAR 76: growth, M, max age, A50 ~1, spawning; LW FishBase (FL west coast, n=1088). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 76 (2023) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/BlackSeaBass
```
