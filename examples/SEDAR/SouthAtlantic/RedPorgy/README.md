# Red Porgy (*Pagrus pagrus*) — US South Atlantic

Stock assessment: **SEDAR 60 (2020)** (SAFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 910 mm TL / 18 y |
| Growth (VB) | L∞ 650 mm, K 0.14 yr⁻¹, t₀ -1.2 |
| Length–weight | W(g) = 0.0150 · L(cm)^3.00 |
| Maturity L50 / M | 300 mm / 0.22 yr⁻¹ |
| Depth (optimum) | 20–200 m (30–100) |
| Temperature (optimum; `temp-bottom`) | 12–28 °C (15–24) |
| Spawning (Jan–Dec) | 0.6 1 1 0.6 0 0 0 0 0 0 0 0.3 |
| Early life | 2.0 mm, 35 d, drift depth 20 m |
| Habitat (juvenile < 150 mm) | hard_bottom:3|sand:1 |
| Habitat (adult) | hard_bottom:8|gravel:3|artificial_reef:10 |
| Fisheries | commercial + recreational, harvest rate F = 0.10 yr⁻¹, minimum size 356 mm |

**All values are approximate demonstration values compiled from the general literature. Check every value against SEDAR 60 (2020) before research use** (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/RedPorgy
```
