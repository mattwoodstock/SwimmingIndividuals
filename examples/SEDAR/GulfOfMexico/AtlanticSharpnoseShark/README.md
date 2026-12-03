# Atlantic Sharpnose Shark (*Rhizoprionodon terraenovae*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 34 (2013; Gulf stock)** (NOAA HMS). Group: HMS shark.

| Input | Value |
|---|---|
| Maximum size / age | 902 mm FL / 18 y |
| Growth (VB) | L∞ 798 mm, K 0.64 yr⁻¹, t₀ -0.8 |
| Length–weight | W(g) = 0.0049279 · L(cm)^3.107 |
| Maturity L50 / M | 625 mm / 0.30 yr⁻¹ |
| Depth (optimum) | 0–280 m (5–50) |
| Temperature (optimum; `temp-surf`) | 16–32 °C (20–30) |
| Spawning (Jan–Dec) | 0 0 0 0 0.6 1 1 0.3 0 0 0 0 |
| Early life | 287 mm, 1 d, drift depth 0 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | commercial + recreational, harvest rate F = 0.08 yr⁻¹, minimum size 0 mm |

**Sources.** SEDAR 34: Gulf growth, L50, max age (FL); LW FishBase (Atlantic coast, TL->FL). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 34 (2013; Gulf stock) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every GulfOfMexico stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/AtlanticSharpnoseShark
```
