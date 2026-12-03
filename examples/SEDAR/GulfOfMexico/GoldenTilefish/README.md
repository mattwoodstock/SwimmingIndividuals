# Golden Tilefish (*Lopholatilus chamaeleonticeps*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 22 (2011)** (GMFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 1250 mm FL / 46 y |
| Growth (VB) | L∞ 830 mm, K 0.11 yr⁻¹, t₀ -3.2 |
| Length–weight | W(g) = 0.0060 · L(cm)^3.17 |
| Maturity L50 / M | 450 mm / 0.08 yr⁻¹ |
| Depth (optimum) | 80–540 m (200–300) |
| Temperature (optimum; `temp-bottom`) | 7–18 °C (9–14) |
| Spawning (Jan–Dec) | 0.3 0.6 1 1 1 0.6 0.3 0 0 0 0 0 |
| Early life | 2.0 mm, 40 d, drift depth 30 m |
| Habitat (juvenile < 300 mm) | mud:4 |
| Habitat (adult) | mud:10 |
| Fisheries | commercial + recreational, harvest rate F = 0.05 yr⁻¹, minimum size 0 mm |

**All values are approximate demonstration values compiled from the general literature. Check every value against SEDAR 22 (2011) before research use** (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every GulfOfMexico stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/GoldenTilefish
```
