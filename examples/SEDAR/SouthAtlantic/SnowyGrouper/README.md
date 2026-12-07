# Snowy Grouper (*Hyporthodus niveatus*) — US South Atlantic

Stock assessment: **SEDAR 36 (2021 update)** (SAFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 1220 mm TL / 56 y |
| Growth (VB) | L∞ 1065 mm, K 0.094 yr⁻¹, t₀ -2.88 |
| Length–weight | W(g) = 0.0259 · L(cm)^2.867 |
| Maturity L50 / M | 585 mm / 0.08 yr⁻¹ |
| Depth (optimum) | 100–400 m (150–250) |
| Temperature (optimum; `temp-bottom`) | 8–22 °C (11–18) |
| Spawning (Jan–Dec) | 0 0 0 0.5 1 1 1 1 0.6 0.2 0 0 |
| Early life | 2.0 mm, 40 d, drift depth 30 m |
| Habitat (juvenile < 300 mm) | hard_bottom:5 |
| Habitat (adult) | hard_bottom:10|gravel:2 |
| Fisheries | commercial + recreational, harvest rate F = 0.05 yr⁻¹, minimum size 0 mm |

**Sources.** SEDAR 36 update: growth, M, max age; LW FishBase (SE US, n=120); L50 = A50 5.6 y on the growth curve. Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 36 (2021 update) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/SnowyGrouper
```
