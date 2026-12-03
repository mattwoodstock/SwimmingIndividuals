# Silk Snapper (*Lutjanus vivanus*) — Eastern Caribbean (US Caribbean: Puerto Rico & USVI)

Stock assessment: **SEDAR 26 (2011; Caribbean)** (CFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 943 mm TL / 29 y |
| Growth (VB) | L∞ 794 mm, K 0.1 yr⁻¹, t₀ -1.5 |
| Length–weight | W(g) = 0.026141 · L(cm)^2.781 |
| Maturity L50 / M | 500 mm / 0.14 yr⁻¹ |
| Depth (optimum) | 60–300 m (100–200) |
| Temperature (optimum; `temp-bottom`) | 14–30 °C (17–26) |
| Spawning (Jan–Dec) | 0.6 0.6 0.6 0.6 0.6 0.6 0.6 0.6 0.6 0.6 0.6 0.6 |
| Early life | 2.0 mm, 30 d, drift depth 20 m |
| Habitat (juvenile < 227 mm) | hard_bottom:3 |
| Habitat (adult) | hard_bottom:10|gravel:3 |
| Fisheries | commercial + recreational, harvest rate F = 0.10 yr⁻¹, minimum size 0 mm |

**Sources.** SEDAR 26: base growth (TL), L50; LW FishBase (St. Croix) converted to TL. Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 26 (2011; Caribbean) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every Caribbean stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/Caribbean/SilkSnapper
```
