# Smooth Dogfish (*Mustelus canis*) — US South Atlantic

Stock assessment: **SEDAR 39 (2015; Atlantic stock)** (NOAA HMS). Group: HMS shark.

| Input | Value |
|---|---|
| Maximum size / age | 1500 mm TL / 16 y |
| Growth (VB) | L∞ 1200 mm, K 0.30 yr⁻¹, t₀ -1.5 |
| Length–weight | W(g) = 0.0040 · L(cm)^3.10 |
| Maturity L50 / M | 850 mm / 0.25 yr⁻¹ |
| Depth (optimum) | 0–300 m (10–100) |
| Temperature (optimum; `temp-bottom`) | 8–28 °C (12–22) |
| Spawning (Jan–Dec) | 0 0 0 0.6 1 1 0.6 0 0 0 0 0 |
| Early life | 300 mm, 1 d, drift depth 0 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | commercial + recreational, harvest rate F = 0.05 yr⁻¹, minimum size 0 mm |

**All values are approximate demonstration values compiled from the general literature. Check every value against SEDAR 39 (2015; Atlantic stock) before research use** (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/SmoothDogfish
```
