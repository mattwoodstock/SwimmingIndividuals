# Cobia (*Rachycentron canadum*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 28 (2013) and 2019 update** (GMFMC). Group: coastal pelagic.

| Input | Value |
|---|---|
| Maximum size / age | 2000 mm FL / 11 y |
| Growth (VB) | L∞ 1281 mm, K 0.42 yr⁻¹, t₀ -0.53 |
| Length–weight | W(g) = 0.00964 · L(cm)^3.03 |
| Maturity L50 / M | 838 mm / 0.38 yr⁻¹ |
| Depth (optimum) | 0–100 m (2–50) |
| Temperature (optimum; `temp-surf`) | 18–32 °C (22–30) |
| Spawning (Jan–Dec) | 0 0 0 0.6 1 1 1 0.8 0.4 0 0 0 |
| Early life | 3.0 mm, 25 d, drift depth 5 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | commercial + recreational, harvest rate F = 0.15 yr⁻¹, minimum size 914 mm |

**Sources.** SEDAR 28: growth, M, max age, A50 2 -> L50; LW from SEDAR 28 SS inputs (9.64e-6 kg, 3.03). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 28 (2013) and 2019 update before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every GulfOfMexico stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/Cobia
```
