# Gray Triggerfish (*Balistes capriscus*) — US South Atlantic

Stock assessment: **SEDAR 41 (2016)** (SAFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 700 mm FL / 15 y |
| Growth (VB) | L∞ 520 mm, K 0.25 yr⁻¹, t₀ -0.8 |
| Length–weight | W(g) = 0.0280 · L(cm)^2.90 |
| Maturity L50 / M | 180 mm / 0.28 yr⁻¹ |
| Depth (optimum) | 10–100 m (20–60) |
| Temperature (optimum; `temp-bottom`) | 14–31 °C (18–28) |
| Spawning (Jan–Dec) | 0 0 0 0 0.5 1 1 1 0.3 0 0 0 |
| Early life | 2.0 mm, 120 d, drift depth 1 m |
| Habitat (juvenile < 150 mm) | sand:1|hard_bottom:3 |
| Habitat (adult) | hard_bottom:8|coral_reef:6|artificial_reef:30 |
| Fisheries | commercial + recreational, harvest rate F = 0.15 yr⁻¹, minimum size 305 mm |

**All values are approximate demonstration values compiled from the general literature. Check every value against SEDAR 41 (2016) before research use** (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/GrayTriggerfish
```
