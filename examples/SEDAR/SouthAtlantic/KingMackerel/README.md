# King Mackerel (*Scomberomorus cavalla*) — US South Atlantic

Stock assessment: **SEDAR 38 (2020 update; Atlantic migratory group)** (SAFMC). Group: coastal pelagic.

| Input | Value |
|---|---|
| Maximum size / age | 1730 mm FL / 24 y |
| Growth (VB) | L∞ 1200 mm, K 0.20 yr⁻¹, t₀ -2.0 |
| Length–weight | W(g) = 0.0058 · L(cm)^3.14 |
| Maturity L50 / M | 650 mm / 0.16 yr⁻¹ |
| Depth (optimum) | 0–140 m (5–60) |
| Temperature (optimum; `temp-surf`) | 20–31 °C (23–29) |
| Spawning (Jan–Dec) | 0 0 0 0 0.6 1 1 1 0.8 0.2 0 0 |
| Early life | 3.0 mm, 20 d, drift depth 5 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | commercial + recreational, harvest rate F = 0.12 yr⁻¹, minimum size 610 mm |

**All values are approximate demonstration values compiled from the general literature. Check every value against SEDAR 38 (2020 update; Atlantic migratory group) before research use** (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/KingMackerel
```
