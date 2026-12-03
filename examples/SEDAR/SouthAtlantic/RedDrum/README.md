# Red Drum (*Sciaenops ocellatus*) — US South Atlantic

Stock assessment: **SEDAR 93 (2024; southern Atlantic stock)** (interstate / council). Group: interstate.

| Input | Value |
|---|---|
| Maximum size / age | 1550 mm TL / 62 y |
| Growth (VB) | L∞ 1132 mm, K 0.296 yr⁻¹, t₀ -0.5 |
| Length–weight | W(g) = 0.0094 · L(cm)^3.04 |
| Maturity L50 / M | 800 mm / 0.10 yr⁻¹ |
| Depth (optimum) | 0–70 m (2–30) |
| Temperature (optimum; `temp-bottom`) | 10–33 °C (18–30) |
| Spawning (Jan–Dec) | 0 0 0 0 0 0 0 0.6 1 1 0.3 0 |
| Early life | 2.0 mm, 25 d, drift depth 5 m |
| Habitat (juvenile < 500 mm) | seagrass:5|mud:2|sand:1 |
| Habitat (adult) | sand:1|mud:1 |
| Fisheries | commercial + recreational, harvest rate F = 0.05 yr⁻¹, minimum size 457 mm |

**Sources.** SEDAR 93 (southern stock): growth (base K), L50, max age (TL). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 93 (2024; southern Atlantic stock) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/RedDrum
```
