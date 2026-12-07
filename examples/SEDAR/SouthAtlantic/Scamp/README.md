# Scamp (*Mycteroperca phenax*) — US South Atlantic

Stock assessment: **SEDAR 68OA (2022)** (SAFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 1070 mm TL / 34 y |
| Growth (VB) | L∞ 787 mm, K 0.15 yr⁻¹, t₀ -1.84 |
| Length–weight | W(g) = 0.0121 · L(cm)^3.00 |
| Maturity L50 / M | 395 mm / 0.155 yr⁻¹ |
| Depth (optimum) | 20–150 m (40–90) |
| Temperature (optimum; `temp-bottom`) | 12–30 °C (16–26) |
| Spawning (Jan–Dec) | 0 0.5 1 1 0.8 0.3 0 0 0 0 0 0 |
| Early life | 2.0 mm, 40 d, drift depth 20 m |
| Habitat (juvenile < 250 mm) | hard_bottom:5|gravel:2 |
| Habitat (adult) | hard_bottom:10|coral_reef:10|artificial_reef:20 |
| Fisheries | commercial + recreational, harvest rate F = 0.10 yr⁻¹, minimum size 508 mm |

**Sources.** SEDAR 68OA: Atlantic growth, M, max age (TL); SEDAR 68 Atlantic female L50 375 mm FL -> TL; LW maxTL (1.21e-8 kg mm). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 68OA (2022) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/Scamp
```
