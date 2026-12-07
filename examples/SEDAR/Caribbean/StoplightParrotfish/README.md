# Stoplight Parrotfish (*Sparisoma viride*) — Eastern Caribbean (US Caribbean: Puerto Rico & USVI)

Stock assessment: **SEDAR 84 (2025; PR/STT/STX)** (CFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 460 mm FL / 20 y |
| Growth (VB) | L∞ 338 mm, K 0.33 yr⁻¹, t₀ -0.52 |
| Length–weight | W(g) = 0.0297 · L(cm)^2.905 |
| Maturity L50 / M | 200 mm / 0.27 yr⁻¹ |
| Depth (optimum) | 0–50 m (2–20) |
| Temperature (optimum; `temp-bottom`) | 22–32 °C (25–29) |
| Spawning (Jan–Dec) | 1 1 1 1 1 1 1 1 1 1 1 1 |
| Early life | 1.5 mm, 50 d, drift depth 10 m |
| Habitat (juvenile < 100 mm) | seagrass:10|coral_reef:10 |
| Habitat (adult) | coral_reef:30|hard_bottom:10 |
| Fisheries | commercial + recreational, harvest rate F = 0.20 yr⁻¹, minimum size 0 mm |

**Sources.** SEDAR 84: growth, max age, largest fish, M = 5.4/tmax (as in SEDAR 84); LW FishBase (St. Croix, n=1693); grazes algal turf on reef and hard bottom (Graze_* traits). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 84 (2025; PR/STT/STX) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every Caribbean stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/Caribbean/StoplightParrotfish
```
