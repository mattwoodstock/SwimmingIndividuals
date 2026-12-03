# Mutton Snapper (*Lutjanus analis*) — US South Atlantic

Stock assessment: **SEDAR 79 (2023; Gulf & South Atlantic)** (SAFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 940 mm FL / 40 y |
| Growth (VB) | L∞ 860 mm, K 0.16 yr⁻¹, t₀ -0.6 |
| Length–weight | W(g) = 0.0150 · L(cm)^3.00 |
| Maturity L50 / M | 420 mm / 0.11 yr⁻¹ |
| Depth (optimum) | 2–120 m (15–60) |
| Temperature (optimum; `temp-bottom`) | 16–32 °C (20–29) |
| Spawning (Jan–Dec) | 0 0 0 0.3 1 1 1 0.3 0 0 0 0 |
| Early life | 2.0 mm, 30 d, drift depth 10 m |
| Habitat (juvenile < 200 mm) | seagrass:20|mangrove:10 |
| Habitat (adult) | hard_bottom:8|coral_reef:15|artificial_reef:20 |
| Fisheries | commercial + recreational, harvest rate F = 0.10 yr⁻¹, minimum size 457 mm |

**All values are approximate demonstration values compiled from the general literature. Check every value against SEDAR 79 (2023; Gulf & South Atlantic) before research use** (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/MuttonSnapper
```
