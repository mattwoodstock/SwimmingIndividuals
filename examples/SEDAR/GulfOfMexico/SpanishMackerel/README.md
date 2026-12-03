# Spanish Mackerel (*Scomberomorus maculatus*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 81 (2023)** (GMFMC). Group: coastal pelagic.

| Input | Value |
|---|---|
| Maximum size / age | 840 mm FL / 11 y |
| Growth (VB) | L∞ 739 mm, K 0.33 yr⁻¹, t₀ -0.99 |
| Length–weight | W(g) = 0.015 · L(cm)^2.862 |
| Maturity L50 / M | 314 mm / 0.38 yr⁻¹ |
| Depth (optimum) | 0–50 m (2–25) |
| Temperature (optimum; `temp-surf`) | 18–32 °C (22–30) |
| Spawning (Jan–Dec) | 0 0 0 0.6 1 0.8 0.8 0.6 0.4 0.1 0 0 |
| Early life | 3.0 mm, 20 d, drift depth 5 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | commercial + recreational, harvest rate F = 0.20 yr⁻¹, minimum size 305 mm |

**Sources.** SEDAR 81: L50, LW, M, max age, spawning; growth FishBase (Gulf & Florida females). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 81 (2023) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every GulfOfMexico stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/SpanishMackerel
```
