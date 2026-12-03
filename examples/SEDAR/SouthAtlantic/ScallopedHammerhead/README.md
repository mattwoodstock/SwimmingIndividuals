# Scalloped Hammerhead (*Sphyrna lewini*) — US South Atlantic

Stock assessment: **SEDAR 77 (2023; Atlantic & Gulf)** (NOAA HMS). Group: HMS shark.

| Input | Value |
|---|---|
| Maximum size / age | 3226 mm FL / 42 y |
| Growth (VB) | L∞ 2805 mm, K 0.05 yr⁻¹, t₀ -3.21 |
| Length–weight | W(g) = 0.00777 · L(cm)^3.067 |
| Maturity L50 / M | 1875 mm / 0.10 yr⁻¹ |
| Depth (optimum) | 0–500 m (10–200) |
| Temperature (optimum; `temp-surf`) | 18–32 °C (22–29) |
| Spawning (Jan–Dec) | 0 0 0 0 1 1 0.5 0 0 0 0 0 |
| Early life | 333 mm, 1 d, drift depth 0 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | commercial + recreational, harvest rate F = 0.03 yr⁻¹, minimum size 0 mm |

**Sources.** SEDAR 77: combined female growth, L50, max age (FL); LW FishBase (NW Atlantic, n=390). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 77 (2023; Atlantic & Gulf) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/ScallopedHammerhead
```
