# Cobia (*Rachycentron canadum*) — US South Atlantic

Stock assessment: **SEDAR 58 (2020; Atlantic)** (SAFMC). Group: coastal pelagic.

| Input | Value |
|---|---|
| Maximum size / age | 2000 mm FL / 16 y |
| Growth (VB) | L∞ 1262 mm, K 0.31 yr⁻¹, t₀ -0.53 |
| Length–weight | W(g) = 0.0060 · L(cm)^3.20 |
| Maturity L50 / M | 686 mm / 0.24 yr⁻¹ |
| Depth (optimum) | 0–100 m (2–50) |
| Temperature (optimum; `temp-surf`) | 18–32 °C (22–30) |
| Spawning (Jan–Dec) | 0 0 0 0.4 1 1 1 0.6 0.2 0 0 0 |
| Early life | 3.0 mm, 25 d, drift depth 5 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | commercial + recreational, harvest rate F = 0.12 yr⁻¹, minimum size 914 mm |

**Sources.** SEDAR 58: growth, A50 2 -> L50. Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 58 (2020; Atlantic) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/Cobia
```
