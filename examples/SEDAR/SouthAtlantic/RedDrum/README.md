# Red Drum (*Sciaenops ocellatus*) — US South Atlantic

Stock assessment: **SEDAR 44 (2015; southern Atlantic stock)** (interstate / council). Group: interstate.

| Input | Value |
|---|---|
| Maximum size / age | 1550 mm TL / 40 y |
| Growth (VB) | L∞ 1000 mm, K 0.20 yr⁻¹, t₀ -0.5 |
| Length–weight | W(g) = 0.0094 · L(cm)^3.04 |
| Maturity L50 / M | 700 mm / 0.10 yr⁻¹ |
| Depth (optimum) | 0–70 m (2–30) |
| Temperature (optimum; `temp-bottom`) | 10–33 °C (18–30) |
| Spawning (Jan–Dec) | 0 0 0 0 0 0 0 0.6 1 1 0.3 0 |
| Early life | 2.0 mm, 25 d, drift depth 5 m |
| Habitat (juvenile < 500 mm) | seagrass:5|mud:2|sand:1 |
| Habitat (adult) | sand:1|mud:1 |
| Fisheries | commercial + recreational, harvest rate F = 0.05 yr⁻¹, minimum size 457 mm |

**All values are approximate demonstration values compiled from the general literature. Check every value against SEDAR 44 (2015; southern Atlantic stock) before research use** (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/RedDrum
```
