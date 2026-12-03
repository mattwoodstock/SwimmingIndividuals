# Dusky Shark (*Carcharhinus obscurus*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 21 (2016 update; Atlantic & Gulf stock)** (NOAA HMS). Group: HMS shark.

| Input | Value |
|---|---|
| Maximum size / age | 3600 mm TL / 42 y |
| Growth (VB) | L∞ 3500 mm, K 0.04 yr⁻¹, t₀ -6.0 |
| Length–weight | W(g) = 0.0050 · L(cm)^3.10 |
| Maturity L50 / M | 2800 mm / 0.08 yr⁻¹ |
| Depth (optimum) | 0–400 m (30–200) |
| Temperature (optimum; `temp-surf`) | 16–31 °C (19–28) |
| Spawning (Jan–Dec) | 0 0 0 0.5 1 1 0.5 0 0 0 0 0 |
| Early life | 900 mm, 1 d, drift depth 0 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | retention prohibited: bycatch with release mortality only |

**All values are approximate demonstration values compiled from the general literature. Check every value against SEDAR 21 (2016 update; Atlantic & Gulf stock) before research use** (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every GulfOfMexico stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/DuskyShark
```
