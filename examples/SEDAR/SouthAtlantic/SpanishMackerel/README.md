# Spanish Mackerel (*Scomberomorus maculatus*) — US South Atlantic

Stock assessment: **SEDAR 78 (2022; Atlantic)** (SAFMC). Group: coastal pelagic.

| Input | Value |
|---|---|
| Maximum size / age | 840 mm FL / 12 y |
| Growth (VB) | L∞ 583 mm, K 0.6 yr⁻¹, t₀ -0.5 |
| Length–weight | W(g) = 0.015 · L(cm)^2.862 |
| Maturity L50 / M | 350 mm / 0.35 yr⁻¹ |
| Depth (optimum) | 0–50 m (2–25) |
| Temperature (optimum; `temp-surf`) | 18–32 °C (22–30) |
| Spawning (Jan–Dec) | 0 0 0 0.6 1 1 1 1 0.6 0.1 0 0 |
| Early life | 3.0 mm, 20 d, drift depth 5 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | commercial + recreational, harvest rate F = 0.20 yr⁻¹, minimum size 305 mm |

**Sources.** SEDAR 78: growth, M, max age; LW from SEDAR 81. Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 78 (2022; Atlantic) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/SpanishMackerel
```
