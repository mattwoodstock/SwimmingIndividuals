# Black Sea Bass (*Centropristis striata*) — US South Atlantic

Stock assessment: **SEDAR 76 (2023)** (SAFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 600 mm TL / 11 y |
| Growth (VB) | L∞ 520 mm, K 0.18 yr⁻¹, t₀ -1.2 |
| Length–weight | W(g) = 0.0136 · L(cm)^3.05 |
| Maturity L50 / M | 190 mm / 0.38 yr⁻¹ |
| Depth (optimum) | 2–120 m (10–60) |
| Temperature (optimum; `temp-bottom`) | 7–30 °C (11–24) |
| Spawning (Jan–Dec) | 0.3 0.8 1 1 0.6 0.1 0 0 0 0 0 0.1 |
| Early life | 2.0 mm, 35 d, drift depth 15 m |
| Habitat (juvenile < 120 mm) | hard_bottom:5|gravel:3|sand:0.5 |
| Habitat (adult) | hard_bottom:10|artificial_reef:30|gravel:2 |
| Fisheries | commercial + recreational, harvest rate F = 0.20 yr⁻¹, minimum size 330 mm |

**All values are approximate demonstration values compiled from the general literature. Check every value against SEDAR 76 (2023) before research use** (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/BlackSeaBass
```
