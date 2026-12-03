# Yellowtail Snapper (*Ocyurus chrysurus*) — Eastern Caribbean (US Caribbean: Puerto Rico & USVI)

Stock assessment: **SEDAR 84 (2024; PR/STT/STX)** (CFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 860 mm FL / 17 y |
| Growth (VB) | L∞ 450 mm, K 0.25 yr⁻¹, t₀ -1.0 |
| Length–weight | W(g) = 0.0168 · L(cm)^2.94 |
| Maturity L50 / M | 220 mm / 0.25 yr⁻¹ |
| Depth (optimum) | 2–70 m (10–40) |
| Temperature (optimum; `temp-bottom`) | 20–32 °C (24–29) |
| Spawning (Jan–Dec) | 0.3 0.6 1 1 1 1 0.8 0.5 0.3 0.3 0.3 0.3 |
| Early life | 2.0 mm, 30 d, drift depth 10 m |
| Habitat (juvenile < 120 mm) | seagrass:15|mangrove:10 |
| Habitat (adult) | coral_reef:20|hard_bottom:8 |
| Fisheries | commercial + recreational, harvest rate F = 0.15 yr⁻¹, minimum size 305 mm |

**All values are approximate demonstration values compiled from the general literature. Check every value against SEDAR 84 (2024; PR/STT/STX) before research use** (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every Caribbean stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/Caribbean/YellowtailSnapper
```
