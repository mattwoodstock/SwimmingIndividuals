# Almaco Jack (*Seriola rivoliana*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 49 (2016)** (GMFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 1600 mm FL / 10 y |
| Growth (VB) | L∞ 900 mm, K 0.30 yr⁻¹, t₀ -0.8 |
| Length–weight | W(g) = 0.0170 · L(cm)^2.92 |
| Maturity L50 / M | 500 mm / 0.30 yr⁻¹ |
| Depth (optimum) | 15–250 m (30–100) |
| Temperature (optimum; `temp-bottom`) | 14–32 °C (18–28) |
| Spawning (Jan–Dec) | 0 0 0.3 0.6 1 1 1 0.8 0.6 0.3 0 0 |
| Early life | 3.0 mm, 30 d, drift depth 5 m |
| Habitat (juvenile < 250 mm) | none |
| Habitat (adult) | hard_bottom:5|artificial_reef:30|platform:50 |
| Fisheries | commercial + recreational, harvest rate F = 0.12 yr⁻¹, minimum size 0 mm |

**Sources.** SEDAR 49 has no life-history studies; values from FishBase and congeners (unchanged). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 49 (2016) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every GulfOfMexico stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/AlmacoJack
```
