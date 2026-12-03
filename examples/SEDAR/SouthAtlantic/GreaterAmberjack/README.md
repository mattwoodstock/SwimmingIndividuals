# Greater Amberjack (*Seriola dumerili*) — US South Atlantic

Stock assessment: **SEDAR 59 (2020)** (SAFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 1900 mm FL / 17 y |
| Growth (VB) | L∞ 1204 mm, K 0.284 yr⁻¹, t₀ -0.786 |
| Length–weight | W(g) = 0.07046 · L(cm)^2.633 |
| Maturity L50 / M | 730 mm / 0.25 yr⁻¹ |
| Depth (optimum) | 15–360 m (25–150) |
| Temperature (optimum; `temp-bottom`) | 14–32 °C (18–28) |
| Spawning (Jan–Dec) | 0 0.3 1 1 1 0.6 0.1 0 0 0 0 0 |
| Early life | 3.0 mm, 30 d, drift depth 5 m |
| Habitat (juvenile < 300 mm) | none |
| Habitat (adult) | hard_bottom:5|coral_reef:5|artificial_reef:40 |
| Fisheries | commercial + recreational, harvest rate F = 0.15 yr⁻¹, minimum size 711 mm |

**Sources.** SEDAR 59: growth, M, max age; LW from SEDAR 70. Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 59 (2020) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/GreaterAmberjack
```
