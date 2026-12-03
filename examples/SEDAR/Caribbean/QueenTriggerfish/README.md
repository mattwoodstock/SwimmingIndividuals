# Queen Triggerfish (*Balistes vetula*) — Eastern Caribbean (US Caribbean: Puerto Rico & USVI)

Stock assessment: **SEDAR 80 (2022)** (CFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 600 mm FL / 23 y |
| Growth (VB) | L∞ 430 mm, K 0.15 yr⁻¹, t₀ -0.585 |
| Length–weight | W(g) = 0.02897 · L(cm)^2.86 |
| Maturity L50 / M | 212 mm / 0.18 yr⁻¹ |
| Depth (optimum) | 2–100 m (5–40) |
| Temperature (optimum; `temp-bottom`) | 20–32 °C (24–29) |
| Spawning (Jan–Dec) | 0 0 0 0 0.3 1 1 1 0.6 0 0 0 |
| Early life | 2.0 mm, 60 d, drift depth 1 m |
| Habitat (juvenile < 120 mm) | seagrass:5|hard_bottom:5 |
| Habitat (adult) | coral_reef:15|hard_bottom:8 |
| Fisheries | commercial + recreational, harvest rate F = 0.15 yr⁻¹, minimum size 0 mm |

**Sources.** SEDAR 80: growth, M, max age, L50; LW FishBase (US Caribbean 2013-2023, n=1457). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 80 (2022) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every Caribbean stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/Caribbean/QueenTriggerfish
```
