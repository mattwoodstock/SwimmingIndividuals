# Atlantic Sharpnose Shark (*Rhizoprionodon terraenovae*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 34 (2013; Gulf stock)** (NOAA HMS). Group: HMS shark.

| Input | Value |
|---|---|
| Maximum size / age | 1100 mm TL / 12 y |
| Growth (VB) | L∞ 900 mm, K 0.50 yr⁻¹, t₀ -0.8 |
| Length–weight | W(g) = 0.0050 · L(cm)^3.10 |
| Maturity L50 / M | 700 mm / 0.30 yr⁻¹ |
| Depth (optimum) | 0–280 m (5–50) |
| Temperature (optimum; `temp-surf`) | 16–32 °C (20–30) |
| Spawning (Jan–Dec) | 0 0 0 0 0.6 1 1 0.3 0 0 0 0 |
| Early life | 350 mm, 1 d, drift depth 0 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | commercial + recreational, harvest rate F = 0.08 yr⁻¹, minimum size 0 mm |

**All values are approximate demonstration values compiled from the general literature. Check every value against SEDAR 34 (2013; Gulf stock) before research use** (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every GulfOfMexico stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/AtlanticSharpnoseShark
```
