# Wreckfish (*Polyprion americanus*) — US South Atlantic

Stock assessment: **SAFMC wreckfish assessment (verify SEDAR number)** (SAFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 2100 mm TL / 76 y |
| Growth (VB) | L∞ 1600 mm, K 0.07 yr⁻¹, t₀ -5.0 |
| Length–weight | W(g) = 0.0130 · L(cm)^3.05 |
| Maturity L50 / M | 800 mm / 0.08 yr⁻¹ |
| Depth (optimum) | 300–600 m (450–600) |
| Temperature (optimum; `temp-bottom`) | 5–18 °C (8–14) |
| Spawning (Jan–Dec) | 1 1 1 0.5 0 0 0 0 0 0 0 0.5 |
| Early life | 3.0 mm, 180 d, drift depth 50 m |
| Habitat (juvenile < 400 mm) | none |
| Habitat (adult) | hard_bottom:20|gravel:2 |
| Fisheries | commercial + recreational, harvest rate F = 0.05 yr⁻¹, minimum size 0 mm |

**All values are approximate demonstration values compiled from the general literature. Check every value against SAFMC wreckfish assessment (verify SEDAR number) before research use** (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/Wreckfish
```
