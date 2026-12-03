# Red Snapper (*Lutjanus campechanus*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 74 (2023)** (GMFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 1000 mm FL / 57 y |
| Growth (VB) | L∞ 856 mm, K 0.19 yr⁻¹, t₀ -0.39 |
| Length–weight | W(g) = 0.0167 · L(cm)^2.95 |
| Maturity L50 / M | 300 mm / 0.094 yr⁻¹ |
| Depth (optimum) | 5–250 m (20–120) |
| Temperature (optimum; `temp-bottom`) | 12–33 °C (16–29) |
| Spawning (Jan–Dec) | 0 0 0 0 0.5 1 1 1 0.6 0.1 0 0 |
| Early life | 2.5 mm, 26 d, drift depth 20 m |
| Habitat (juvenile < 180 mm) | gravel:4|hard_bottom:4|sand:0.5|artificial_reef:40 |
| Habitat (adult) | hard_bottom:8|coral_reef:20|artificial_reef:120|platform:150 |
| Fisheries | commercial + recreational, harvest rate F = 0.08 yr⁻¹, minimum size 406 mm |

**All values are approximate demonstration values compiled from the general literature. Check every value against SEDAR 74 (2023) before research use** (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every GulfOfMexico stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/RedSnapper
```
