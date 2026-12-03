# Black Grouper (*Mycteroperca bonaci*) — US South Atlantic

Stock assessment: **SEDAR 19 (2010; Gulf & South Atlantic)** (SAFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 1500 mm TL / 33 y |
| Growth (VB) | L∞ 1334 mm, K 0.1432 yr⁻¹, t₀ -0.903 |
| Length–weight | W(g) = 0.0104 · L(cm)^3.09 |
| Maturity L50 / M | 820 mm / 0.164 yr⁻¹ |
| Depth (optimum) | 2–100 m (20–60) |
| Temperature (optimum; `temp-bottom`) | 16–32 °C (20–29) |
| Spawning (Jan–Dec) | 1 1 1 0.5 0 0 0 0 0 0 0 0.5 |
| Early life | 2.0 mm, 40 d, drift depth 10 m |
| Habitat (juvenile < 300 mm) | seagrass:10|hard_bottom:5 |
| Habitat (adult) | hard_bottom:8|coral_reef:15|artificial_reef:20 |
| Fisheries | commercial + recreational, harvest rate F = 0.10 yr⁻¹, minimum size 610 mm |

**Sources.** SEDAR 19: growth, max age; M = 5.4/tmax; LW FishBase (Campeche Bank, n=572). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 19 (2010; Gulf & South Atlantic) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/BlackGrouper
```
