# Gray Triggerfish (*Balistes capriscus*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 43 (2015)** (GMFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 700 mm FL / 15 y |
| Growth (VB) | L∞ 590 mm, K 0.14 yr⁻¹, t₀ -1.66 |
| Length–weight | W(g) = 0.0216 · L(cm)^3.007 |
| Maturity L50 / M | 211 mm / 0.14 yr⁻¹ |
| Depth (optimum) | 10–100 m (20–60) |
| Temperature (optimum; `temp-bottom`) | 14–31 °C (18–28) |
| Spawning (Jan–Dec) | 0 0 0 0 0.5 1 1 1 0.3 0 0 0 |
| Early life | 2.0 mm, 120 d, drift depth 1 m |
| Habitat (juvenile < 150 mm) | sand:1|hard_bottom:3 |
| Habitat (adult) | hard_bottom:8|coral_reef:6|artificial_reef:30|platform:20 |
| Fisheries | commercial + recreational, harvest rate F = 0.15 yr⁻¹, minimum size 381 mm |

**Sources.** SEDAR 43: growth, M, A50 1.5 -> L50; LW SEDAR 43 SS inputs (2.16e-5 kg, 3.007). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 43 (2015) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every GulfOfMexico stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/GrayTriggerfish
```
