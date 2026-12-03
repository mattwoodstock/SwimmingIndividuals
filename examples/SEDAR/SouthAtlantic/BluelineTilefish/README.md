# Blueline Tilefish (*Caulolatilus microps*) — US South Atlantic

Stock assessment: **SEDAR 50 (2017)** (SAFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 900 mm FL / 43 y |
| Growth (VB) | L∞ 730 mm, K 0.10 yr⁻¹, t₀ -3.0 |
| Length–weight | W(g) = 0.0090 · L(cm)^3.05 |
| Maturity L50 / M | 450 mm / 0.10 yr⁻¹ |
| Depth (optimum) | 50–300 m (70–235) |
| Temperature (optimum; `temp-bottom`) | 8–22 °C (11–18) |
| Spawning (Jan–Dec) | 0 0.5 1 1 1 1 1 1 1 0.5 0 0 |
| Early life | 2.0 mm, 40 d, drift depth 30 m |
| Habitat (juvenile < 300 mm) | mud:2|sand:1|hard_bottom:2 |
| Habitat (adult) | hard_bottom:5|mud:3|gravel:2 |
| Fisheries | commercial + recreational, harvest rate F = 0.08 yr⁻¹, minimum size 0 mm |

**All values are approximate demonstration values compiled from the general literature. Check every value against SEDAR 50 (2017) before research use** (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/BluelineTilefish
```
