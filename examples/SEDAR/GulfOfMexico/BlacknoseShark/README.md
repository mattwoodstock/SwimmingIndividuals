# Blacknose Shark (*Carcharhinus acronotus*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 21 (2011; Gulf stock)** (NOAA HMS). Group: HMS shark.

| Input | Value |
|---|---|
| Maximum size / age | 1162 mm FL / 20 y |
| Growth (VB) | L∞ 979 mm, K 0.36 yr⁻¹, t₀ -1.62 |
| Length–weight | W(g) = 0.008909 · L(cm)^3.1 |
| Maturity L50 / M | 871 mm / 0.20 yr⁻¹ |
| Depth (optimum) | 0–60 m (2–40) |
| Temperature (optimum; `temp-surf`) | 18–32 °C (22–30) |
| Spawning (Jan–Dec) | 0 0 0 0 1 1 0.5 0 0 0 0 0 |
| Early life | 415 mm, 1 d, drift depth 0 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | commercial + recreational, harvest rate F = 0.05 yr⁻¹, minimum size 0 mm |

**Sources.** SEDAR 21: female growth, A50 -> L50, max age (FL). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 21 (2011; Gulf stock) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every GulfOfMexico stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/BlacknoseShark
```
