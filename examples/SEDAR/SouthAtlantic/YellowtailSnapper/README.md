# Yellowtail Snapper (*Ocyurus chrysurus*) — US South Atlantic

Stock assessment: **SEDAR 64 (2020; SE US)** (SAFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 860 mm FL / 28 y |
| Growth (VB) | L∞ 450 mm, K 0.20 yr⁻¹, t₀ -1.3 |
| Length–weight | W(g) = 0.0168 · L(cm)^2.94 |
| Maturity L50 / M | 200 mm / 0.20 yr⁻¹ |
| Depth (optimum) | 2–70 m (10–40) |
| Temperature (optimum; `temp-bottom`) | 18–32 °C (22–29) |
| Spawning (Jan–Dec) | 0 0 0 0.6 1 1 1 0.6 0 0 0 0 |
| Early life | 2.0 mm, 30 d, drift depth 10 m |
| Habitat (juvenile < 120 mm) | seagrass:15|mangrove:10 |
| Habitat (adult) | coral_reef:20|hard_bottom:8|artificial_reef:10 |
| Fisheries | commercial + recreational, harvest rate F = 0.15 yr⁻¹, minimum size 305 mm |

**All values are approximate demonstration values compiled from the general literature. Check every value against SEDAR 64 (2020; SE US) before research use** (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/YellowtailSnapper
```
