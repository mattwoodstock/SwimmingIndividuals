# Red Grouper (*Epinephelus morio*) — US South Atlantic

Stock assessment: **SEDAR 53 (2017)** (SAFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 1250 mm TL / 26 y |
| Growth (VB) | L∞ 850 mm, K 0.14 yr⁻¹, t₀ -0.6 |
| Length–weight | W(g) = 0.0118 · L(cm)^3.05 |
| Maturity L50 / M | 400 mm / 0.14 yr⁻¹ |
| Depth (optimum) | 5–200 m (25–100) |
| Temperature (optimum; `temp-bottom`) | 12–31 °C (16–26) |
| Spawning (Jan–Dec) | 0 0.5 1 1 0.6 0.2 0 0 0 0 0 0 |
| Early life | 2.0 mm, 35 d, drift depth 10 m |
| Habitat (juvenile < 250 mm) | hard_bottom:5 |
| Habitat (adult) | hard_bottom:10|coral_reef:10|artificial_reef:15 |
| Fisheries | commercial + recreational, harvest rate F = 0.10 yr⁻¹, minimum size 508 mm |

**All values are approximate demonstration values compiled from the general literature. Check every value against SEDAR 53 (2017) before research use** (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/RedGrouper
```
