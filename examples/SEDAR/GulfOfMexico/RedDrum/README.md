# Red Drum (*Sciaenops ocellatus*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 49 (2016)** (interstate / council). Group: interstate.

| Input | Value |
|---|---|
| Maximum size / age | 1426 mm FL / 42 y |
| Growth (VB) | L∞ 881 mm, K 0.32 yr⁻¹, t₀ -1.29 |
| Length–weight | W(g) = 0.012112 · L(cm)^3.04 |
| Maturity L50 / M | 644 mm / 0.17 yr⁻¹ |
| Depth (optimum) | 0–70 m (2–30) |
| Temperature (optimum; `temp-bottom`) | 10–33 °C (18–30) |
| Spawning (Jan–Dec) | 0 0 0 0 0 0 0 0.6 1 1 0.3 0 |
| Early life | 2.0 mm, 25 d, drift depth 5 m |
| Habitat (juvenile < 460 mm) | seagrass:10|mangrove:10|sand:1 |
| Habitat (adult) | sand:1|mud:1 |
| Fisheries | commercial + recreational, harvest rate F = 0.05 yr⁻¹, minimum size 420 mm |

**Sources.** SEDAR 49: growth, M, max age. Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 49 (2016) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every GulfOfMexico stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/RedDrum
```
