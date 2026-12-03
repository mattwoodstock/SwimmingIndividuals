# Black Grouper (*Mycteroperca bonaci*) — US South Atlantic

Stock assessment: **SEDAR 19 (2010; Gulf & South Atlantic)** (SAFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 1500 mm TL / 33 y |
| Growth (VB) | L∞ 1350 mm, K 0.14 yr⁻¹, t₀ -0.6 |
| Length–weight | W(g) = 0.0094 · L(cm)^3.06 |
| Maturity L50 / M | 820 mm / 0.13 yr⁻¹ |
| Depth (optimum) | 2–100 m (20–60) |
| Temperature (optimum; `temp-bottom`) | 16–32 °C (20–29) |
| Spawning (Jan–Dec) | 1 1 1 0.5 0 0 0 0 0 0 0 0.5 |
| Early life | 2.0 mm, 40 d, drift depth 10 m |
| Habitat (juvenile < 300 mm) | seagrass:10|hard_bottom:5 |
| Habitat (adult) | hard_bottom:8|coral_reef:15|artificial_reef:20 |
| Fisheries | commercial + recreational, harvest rate F = 0.10 yr⁻¹, minimum size 610 mm |

**All values are approximate demonstration values compiled from the general literature. Check every value against SEDAR 19 (2010; Gulf & South Atlantic) before research use** (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/BlackGrouper
```
