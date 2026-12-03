# Atlantic Menhaden (*Brevoortia tyrannus*) — US South Atlantic

Stock assessment: **SEDAR 69 (2020; coastwide)** (interstate / council). Group: interstate.

| Input | Value |
|---|---|
| Maximum size / age | 450 mm FL / 10 y |
| Growth (VB) | L∞ 330 mm, K 0.40 yr⁻¹, t₀ -0.5 |
| Length–weight | W(g) = 0.0110 · L(cm)^3.10 |
| Maturity L50 / M | 200 mm / 0.50 yr⁻¹ |
| Depth (optimum) | 0–60 m (2–30) |
| Temperature (optimum; `temp-surf`) | 6–32 °C (12–26) |
| Spawning (Jan–Dec) | 1 1 0.6 0.2 0 0 0 0 0 0.3 0.8 1 |
| Early life | 2.0 mm, 60 d, drift depth 5 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | commercial + recreational, harvest rate F = 0.40 yr⁻¹, minimum size 0 mm |

**All values are approximate demonstration values compiled from the general literature. Check every value against SEDAR 69 (2020; coastwide) before research use** (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/AtlanticMenhaden
```
