# Yellowedge Grouper (*Hyporthodus flavolimbatus*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 85 (2023)** (GMFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 1150 mm TL / 85 y |
| Growth (VB) | L∞ 1000 mm, K 0.08 yr⁻¹, t₀ -1.5 |
| Length–weight | W(g) = 0.0102 · L(cm)^3.06 |
| Maturity L50 / M | 500 mm / 0.06 yr⁻¹ |
| Depth (optimum) | 60–370 m (120–280) |
| Temperature (optimum; `temp-bottom`) | 8–22 °C (11–18) |
| Spawning (Jan–Dec) | 0 0 0.3 0.6 1 1 1 0.8 0.5 0.2 0 0 |
| Early life | 2.0 mm, 40 d, drift depth 30 m |
| Habitat (juvenile < 300 mm) | hard_bottom:5|mud:1 |
| Habitat (adult) | hard_bottom:10|gravel:2|mud:1 |
| Fisheries | commercial + recreational, harvest rate F = 0.05 yr⁻¹, minimum size 0 mm |

**All values are approximate demonstration values compiled from the general literature. Check every value against SEDAR 85 (2023) before research use** (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every GulfOfMexico stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/YellowedgeGrouper
```
