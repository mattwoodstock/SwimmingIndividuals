# Red Hind (*Epinephelus guttatus*) — Eastern Caribbean (US Caribbean: Puerto Rico & USVI)

Stock assessment: **SEDAR 35 (2014)** (CFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 760 mm TL / 22 y |
| Growth (VB) | L∞ 515 mm, K 0.101 yr⁻¹, t₀ -2.944 |
| Length–weight | W(g) = 0.0118 · L(cm)^3.05 |
| Maturity L50 / M | 250 mm / 0.21 yr⁻¹ |
| Depth (optimum) | 2–100 m (10–60) |
| Temperature (optimum; `temp-bottom`) | 20–32 °C (24–29) |
| Spawning (Jan–Dec) | 1 1 0.3 0 0 0 0 0 0 0 0 0.6 |
| Early life | 1.5 mm, 40 d, drift depth 10 m |
| Habitat (juvenile < 150 mm) | seagrass:5|hard_bottom:5 |
| Habitat (adult) | coral_reef:20|hard_bottom:10 |
| Fisheries | commercial + recreational, harvest rate F = 0.15 yr⁻¹, minimum size 0 mm |

**Sources.** SEDAR 35: growth (Sadovy et al., Puerto Rico), M from tmax 18-22 (Hewitt & Hoenig). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 35 (2014) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every Caribbean stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/Caribbean/RedHind
```
