# Greater Amberjack (*Seriola dumerili*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 70 (2020)** (GMFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 1900 mm FL / 17 y |
| Growth (VB) | L∞ 1307 mm, K 0.23 yr⁻¹, t₀ -0.757 |
| Length–weight | W(g) = 0.07046 · L(cm)^2.633 |
| Maturity L50 / M | 827 mm / 0.28 yr⁻¹ |
| Depth (optimum) | 15–360 m (25–150) |
| Temperature (optimum; `temp-bottom`) | 14–32 °C (18–28) |
| Spawning (Jan–Dec) | 0 0.3 1 1 1 0.6 0.1 0 0 0 0 0 |
| Early life | 3.0 mm, 30 d, drift depth 5 m |
| Habitat (juvenile < 300 mm) | none |
| Habitat (adult) | hard_bottom:5|coral_reef:5|artificial_reef:40|platform:60 |
| Fisheries | commercial + recreational, harvest rate F = 0.15 yr⁻¹, minimum size 864 mm |

**Sources.** SEDAR 70: growth, LW (whole), L50, M. Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 70 (2020) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every GulfOfMexico stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/GreaterAmberjack
```
