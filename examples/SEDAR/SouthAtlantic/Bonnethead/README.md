# Bonnethead (*Sphyrna tiburo*) — US South Atlantic

Stock assessment: **SEDAR 34 (2013; Atlantic stock)** (NOAA HMS). Group: HMS shark.

| Input | Value |
|---|---|
| Maximum size / age | 1245 mm FL / 18 y |
| Growth (VB) | L∞ 1032 mm, K 0.19 yr⁻¹, t₀ -1.76 |
| Length–weight | W(g) = 0.008909 · L(cm)^3.1 |
| Maturity L50 / M | 816 mm / 0.30 yr⁻¹ |
| Depth (optimum) | 0–80 m (1–20) |
| Temperature (optimum; `temp-surf`) | 18–33 °C (22–30) |
| Spawning (Jan–Dec) | 0 0 0 0 0 0 0 0.5 1 0.5 0 0 |
| Early life | 290 mm, 1 d, drift depth 0 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | commercial + recreational, harvest rate F = 0.05 yr⁻¹, minimum size 0 mm |

**Sources.** SEDAR 34: Atlantic female growth, L50, max age, pupping (FL). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 34 (2013; Atlantic stock) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/Bonnethead
```
