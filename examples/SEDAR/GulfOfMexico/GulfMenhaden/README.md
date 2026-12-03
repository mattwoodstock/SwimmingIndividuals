# Gulf Menhaden (*Brevoortia patronus*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 63 (2018)** (interstate / council). Group: interstate.

| Input | Value |
|---|---|
| Maximum size / age | 300 mm FL / 6 y |
| Growth (VB) | L∞ 260 mm, K 0.50 yr⁻¹, t₀ -0.7 |
| Length–weight | W(g) = 0.0130 · L(cm)^3.10 |
| Maturity L50 / M | 150 mm / 1.10 yr⁻¹ |
| Depth (optimum) | 0–60 m (2–20) |
| Temperature (optimum; `temp-surf`) | 10–34 °C (16–30) |
| Spawning (Jan–Dec) | 1 1 1 0.3 0 0 0 0 0 0.3 0.8 1 |
| Early life | 2.0 mm, 45 d, drift depth 5 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | commercial + recreational, harvest rate F = 0.50 yr⁻¹, minimum size 0 mm |

**All values are approximate demonstration values compiled from the general literature. Check every value against SEDAR 63 (2018) before research use** (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every GulfOfMexico stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/GulfMenhaden
```
