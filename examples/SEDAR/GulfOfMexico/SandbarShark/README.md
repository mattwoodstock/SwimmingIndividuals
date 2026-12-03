# Sandbar Shark (*Carcharhinus plumbeus*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 54 (2017; Atlantic & Gulf stock)** (NOAA HMS). Group: HMS shark.

| Input | Value |
|---|---|
| Maximum size / age | 2400 mm TL / 31 y |
| Growth (VB) | L∞ 1900 mm, K 0.09 yr⁻¹, t₀ -3.0 |
| Length–weight | W(g) = 0.0050 · L(cm)^3.10 |
| Maturity L50 / M | 1500 mm / 0.10 yr⁻¹ |
| Depth (optimum) | 10–280 m (20–100) |
| Temperature (optimum; `temp-surf`) | 15–32 °C (20–28) |
| Spawning (Jan–Dec) | 0 0 0 0 1 1 0.5 0 0 0 0 0 |
| Early life | 600 mm, 1 d, drift depth 0 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | retention prohibited: bycatch with release mortality only |

**All values are approximate demonstration values compiled from the general literature. Check every value against SEDAR 54 (2017; Atlantic & Gulf stock) before research use** (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every GulfOfMexico stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/SandbarShark
```
