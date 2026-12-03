# Snowy Grouper (*Hyporthodus niveatus*) — US South Atlantic

Stock assessment: **SEDAR 36 (2021 update)** (SAFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 1220 mm TL / 56 y |
| Growth (VB) | L∞ 1100 mm, K 0.08 yr⁻¹, t₀ -1.5 |
| Length–weight | W(g) = 0.0102 · L(cm)^3.06 |
| Maturity L50 / M | 550 mm / 0.08 yr⁻¹ |
| Depth (optimum) | 100–400 m (150–250) |
| Temperature (optimum; `temp-bottom`) | 8–22 °C (11–18) |
| Spawning (Jan–Dec) | 0 0 0 0.5 1 1 1 1 0.6 0.2 0 0 |
| Early life | 2.0 mm, 40 d, drift depth 30 m |
| Habitat (juvenile < 300 mm) | hard_bottom:5 |
| Habitat (adult) | hard_bottom:10|gravel:2 |
| Fisheries | commercial + recreational, harvest rate F = 0.05 yr⁻¹, minimum size 0 mm |

**All values are approximate demonstration values compiled from the general literature. Check every value against SEDAR 36 (2021 update) before research use** (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/SnowyGrouper
```
