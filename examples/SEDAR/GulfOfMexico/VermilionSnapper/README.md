# Vermilion Snapper (*Rhomboplites aurorubens*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 67 (2020)** (GMFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 630 mm FL / 26 y |
| Growth (VB) | L∞ 353 mm, K 0.32 yr⁻¹, t₀ -0.95 |
| Length–weight | W(g) = 0.0165 · L(cm)^2.95 |
| Maturity L50 / M | 160 mm / 0.25 yr⁻¹ |
| Depth (optimum) | 15–200 m (40–100) |
| Temperature (optimum; `temp-bottom`) | 14–32 °C (18–28) |
| Spawning (Jan–Dec) | 0 0 0 0.5 1 1 1 1 0.6 0.2 0 0 |
| Early life | 2.0 mm, 30 d, drift depth 20 m |
| Habitat (juvenile < 120 mm) | hard_bottom:3|gravel:2 |
| Habitat (adult) | hard_bottom:8|coral_reef:6|artificial_reef:20|platform:20 |
| Fisheries | commercial + recreational, harvest rate F = 0.15 yr⁻¹, minimum size 254 mm |

**All values are approximate demonstration values compiled from the general literature. Check every value against SEDAR 67 (2020) before research use** (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every GulfOfMexico stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/VermilionSnapper
```
