# Scalloped Hammerhead (*Sphyrna lewini*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 77 (2023; Atlantic & Gulf)** (NOAA HMS). Group: HMS shark.

| Input | Value |
|---|---|
| Maximum size / age | 3500 mm TL / 30 y |
| Growth (VB) | L∞ 3000 mm, K 0.10 yr⁻¹, t₀ -2.0 |
| Length–weight | W(g) = 0.0040 · L(cm)^3.15 |
| Maturity L50 / M | 2000 mm / 0.10 yr⁻¹ |
| Depth (optimum) | 0–500 m (10–200) |
| Temperature (optimum; `temp-surf`) | 18–32 °C (22–29) |
| Spawning (Jan–Dec) | 0 0 0 0 1 1 1 0.5 0 0 0 0 |
| Early life | 450 mm, 1 d, drift depth 0 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | commercial + recreational, harvest rate F = 0.03 yr⁻¹, minimum size 0 mm |

**All values are approximate demonstration values compiled from the general literature. Check every value against SEDAR 77 (2023; Atlantic & Gulf) before research use** (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every GulfOfMexico stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/ScallopedHammerhead
```
