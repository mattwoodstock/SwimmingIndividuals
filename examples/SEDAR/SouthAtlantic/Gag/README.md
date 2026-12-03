# Gag (*Mycteroperca microlepis*) — US South Atlantic

Stock assessment: **SEDAR 71 (2021)** (SAFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 1450 mm TL / 30 y |
| Growth (VB) | L∞ 1161 mm, K 0.168 yr⁻¹, t₀ -1.11 |
| Length–weight | W(g) = 0.008916 · L(cm)^3.05 |
| Maturity L50 / M | 716 mm / 0.15 yr⁻¹ |
| Depth (optimum) | 2–150 m (20–80) |
| Temperature (optimum; `temp-bottom`) | 10–31 °C (15–27) |
| Spawning (Jan–Dec) | 0.6 1 1 0.5 0 0 0 0 0 0 0 0.2 |
| Early life | 2.0 mm, 45 d, drift depth 10 m |
| Habitat (juvenile < 300 mm) | seagrass:30|hard_bottom:3 |
| Habitat (adult) | hard_bottom:8|coral_reef:10|artificial_reef:40 |
| Fisheries | commercial + recreational, harvest rate F = 0.10 yr⁻¹, minimum size 610 mm |

**Sources.** SEDAR 71: growth, A50 -> L50, M, max age (TL); LW from SEDAR 72 converted to TL. Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 71 (2021) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/Gag
```
