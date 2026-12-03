# Gray Triggerfish (*Balistes capriscus*) — US South Atlantic

Stock assessment: **SEDAR 82 (2024)** (SAFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 700 mm FL / 16 y |
| Growth (VB) | L∞ 441 mm, K 0.356 yr⁻¹, t₀ -0.943 |
| Length–weight | W(g) = 0.0163 · L(cm)^3.084 |
| Maturity L50 / M | 180 mm / 0.38 yr⁻¹ |
| Depth (optimum) | 10–100 m (20–60) |
| Temperature (optimum; `temp-bottom`) | 14–31 °C (18–28) |
| Spawning (Jan–Dec) | 0 0 0 0 0.5 1 1 1 0.3 0 0 0 |
| Early life | 2.0 mm, 120 d, drift depth 1 m |
| Habitat (juvenile < 150 mm) | sand:1|hard_bottom:3 |
| Habitat (adult) | hard_bottom:8|coral_reef:6|artificial_reef:30 |
| Fisheries | commercial + recreational, harvest rate F = 0.15 yr⁻¹, minimum size 305 mm |

**Sources.** SEDAR 82: growth, M, max age; LW FishBase (SE US, n=1170). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 82 (2024) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/GrayTriggerfish
```
