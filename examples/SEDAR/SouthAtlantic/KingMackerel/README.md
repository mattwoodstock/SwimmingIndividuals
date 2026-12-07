# King Mackerel (*Scomberomorus cavalla*) — US South Atlantic

Stock assessment: **SEDAR 38 (2020 update; Atlantic migratory group)** (SAFMC). Group: coastal pelagic.

| Input | Value |
|---|---|
| Maximum size / age | 1730 mm FL / 24 y |
| Growth (VB) | L∞ 1224 mm, K 0.2039 yr⁻¹, t₀ -2.295 |
| Length–weight | W(g) = 0.0073141 · L(cm)^3.009 |
| Maturity L50 / M | 581 mm / 0.174 yr⁻¹ |
| Depth (optimum) | 0–140 m (5–60) |
| Temperature (optimum; `temp-surf`) | 20–31 °C (23–29) |
| Spawning (Jan–Dec) | 0 0 0 0 0.6 1 1 1 0.8 0.2 0 0 |
| Early life | 3.0 mm, 20 d, drift depth 5 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | commercial + recreational, harvest rate F = 0.12 yr⁻¹, minimum size 610 mm |

**Sources.** SEDAR 38: Atlantic female growth, M; LW from Gulf; L50 58.1 cm FL (SEDAR 38 SS inputs). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 38 (2020 update; Atlantic migratory group) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/KingMackerel
```
