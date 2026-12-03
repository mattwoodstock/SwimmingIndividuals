# Sandbar Shark (*Carcharhinus plumbeus*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 54 (2017; Atlantic & Gulf stock)** (NOAA HMS). Group: HMS shark.

| Input | Value |
|---|---|
| Maximum size / age | 1944 mm FL / 31 y |
| Growth (VB) | L∞ 1833 mm, K 0.124 yr⁻¹, t₀ -3.098 |
| Length–weight | W(g) = 0.010885 · L(cm)^3.012 |
| Maturity L50 / M | 1530 mm / 0.117 yr⁻¹ |
| Depth (optimum) | 10–280 m (20–100) |
| Temperature (optimum; `temp-surf`) | 15–32 °C (20–28) |
| Spawning (Jan–Dec) | 0 0 0 0 1 1 0.5 0 0 0 0 0 |
| Early life | 486 mm, 1 d, drift depth 0 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | retention prohibited: bycatch with release mortality only |

**Sources.** SEDAR 54: female growth, LW, L50, adult M, max age (FL). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 54 (2017; Atlantic & Gulf stock) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every GulfOfMexico stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/SandbarShark
```
