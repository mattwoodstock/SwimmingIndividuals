# Cobia (*Rachycentron canadum*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 28 (2013)** (GMFMC). Group: coastal pelagic.

| Input | Value |
|---|---|
| Maximum size / age | 2000 mm FL / 14 y |
| Growth (VB) | L∞ 1300 mm, K 0.30 yr⁻¹, t₀ -1.0 |
| Length–weight | W(g) = 0.0060 · L(cm)^3.20 |
| Maturity L50 / M | 650 mm / 0.30 yr⁻¹ |
| Depth (optimum) | 0–100 m (2–50) |
| Temperature (optimum; `temp-surf`) | 18–32 °C (22–30) |
| Spawning (Jan–Dec) | 0 0 0 0.6 1 1 1 0.8 0.4 0 0 0 |
| Early life | 3.0 mm, 25 d, drift depth 5 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | commercial + recreational, harvest rate F = 0.15 yr⁻¹, minimum size 914 mm |

**All values are approximate demonstration values compiled from the general literature. Check every value against SEDAR 28 (2013) before research use** (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every GulfOfMexico stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/Cobia
```
