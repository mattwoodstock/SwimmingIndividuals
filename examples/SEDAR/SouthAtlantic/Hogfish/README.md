# Hogfish (*Lachnolaimus maximus*) — US South Atlantic

Stock assessment: **SEDAR 94 (2025; East Florida/Florida Keys stock)** (SAFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 910 mm FL / 16 y |
| Growth (VB) | L∞ 531 mm, K 0.223 yr⁻¹, t₀ -0.571 |
| Length–weight | W(g) = 0.025511 · L(cm)^2.927 |
| Maturity L50 / M | 232 mm / 0.18 yr⁻¹ |
| Depth (optimum) | 2–60 m (5–30) |
| Temperature (optimum; `temp-bottom`) | 14–32 °C (19–29) |
| Spawning (Jan–Dec) | 1 1 1 0.6 0.2 0 0 0 0 0 0.2 0.6 |
| Early life | 2.0 mm, 30 d, drift depth 10 m |
| Habitat (juvenile < 150 mm) | seagrass:10|hard_bottom:3 |
| Habitat (adult) | hard_bottom:10|coral_reef:10|seagrass:2 |
| Fisheries | commercial + recreational, harvest rate F = 0.10 yr⁻¹, minimum size 406 mm |

**Sources.** SEDAR 94 (East Florida/Florida Keys stock): growth, L50, max age; LW from West Florida Shelf stock. Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 94 (2025; East Florida/Florida Keys stock) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/Hogfish
```
