# Blacktip Shark (*Carcharhinus limbatus*) — US South Atlantic

Stock assessment: **SEDAR 65 (2020; Atlantic stock)** (NOAA HMS). Group: HMS shark.

| Input | Value |
|---|---|
| Maximum size / age | 1600 mm FL / 22 y |
| Growth (VB) | L∞ 1280 mm, K 0.18 yr⁻¹, t₀ -1.5 |
| Length–weight | W(g) = 0.01 · L(cm)^3.055 |
| Maturity L50 / M | 1000 mm / 0.15 yr⁻¹ |
| Depth (optimum) | 0–60 m (2–30) |
| Temperature (optimum; `temp-surf`) | 18–32 °C (22–30) |
| Spawning (Jan–Dec) | 0 0 0 0.3 1 1 0.2 0 0 0 0 0 |
| Early life | 480 mm, 1 d, drift depth 0 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | commercial + recreational, harvest rate F = 0.08 yr⁻¹, minimum size 0 mm |

**Sources.** Lengths converted to FL; LW from SEDAR 29 update (Gulf). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 65 (2020; Atlantic stock) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/BlacktipShark
```
