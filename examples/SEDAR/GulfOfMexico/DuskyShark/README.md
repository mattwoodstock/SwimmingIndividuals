# Dusky Shark (*Carcharhinus obscurus*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 21 (2016 update; Atlantic & Gulf stock)** (NOAA HMS). Group: HMS shark.

| Input | Value |
|---|---|
| Maximum size / age | 4028 mm FL / 40 y |
| Growth (VB) | L∞ 3503 mm, K 0.039 yr⁻¹, t₀ -7.04 |
| Length–weight | W(g) = 0.032415 · L(cm)^2.786 |
| Maturity L50 / M | 2283 mm / 0.066 yr⁻¹ |
| Depth (optimum) | 0–400 m (30–200) |
| Temperature (optimum; `temp-surf`) | 16–31 °C (19–28) |
| Spawning (Jan–Dec) | 0 0 0 0.5 1 1 0.5 0 0 0 0 0 |
| Early life | 738 mm, 1 d, drift depth 0 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | retention prohibited: bycatch with release mortality only |

**Sources.** SEDAR 21 update: growth, LW, M, max age, A50 ~20 -> L50 (FL). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 21 (2016 update; Atlantic & Gulf stock) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every GulfOfMexico stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/DuskyShark
```
