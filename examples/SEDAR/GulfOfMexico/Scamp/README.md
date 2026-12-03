# Scamp (*Mycteroperca phenax*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 68 (2021)** (GMFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 1070 mm TL / 30 y |
| Growth (VB) | L∞ 700 mm, K 0.14 yr⁻¹, t₀ -1.0 |
| Length–weight | W(g) = 0.0115 · L(cm)^3.05 |
| Maturity L50 / M | 330 mm / 0.15 yr⁻¹ |
| Depth (optimum) | 20–150 m (40–90) |
| Temperature (optimum; `temp-bottom`) | 12–30 °C (16–26) |
| Spawning (Jan–Dec) | 0 0.5 1 1 0.8 0.3 0 0 0 0 0 0 |
| Early life | 2.0 mm, 40 d, drift depth 20 m |
| Habitat (juvenile < 250 mm) | hard_bottom:5|gravel:2 |
| Habitat (adult) | hard_bottom:10|coral_reef:10|artificial_reef:20|platform:15 |
| Fisheries | commercial + recreational, harvest rate F = 0.10 yr⁻¹, minimum size 508 mm |

**All values are approximate demonstration values compiled from the general literature. Check every value against SEDAR 68 (2021) before research use** (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every GulfOfMexico stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/Scamp
```
