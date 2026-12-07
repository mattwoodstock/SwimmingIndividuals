# Queen Conch (*Aliger gigas*) — Eastern Caribbean (US Caribbean: Puerto Rico & USVI)

Stock assessment: **SEDAR 14 (2007)** (CFMC). Group: invertebrate.

| Input | Value |
|---|---|
| Maximum size / age | 300 mm SL / 30 y |
| Growth (VB) | L∞ 251 mm, K 0.47 yr⁻¹, t₀ 0.0 |
| Length–weight | W(g) = 0.0700 · L(cm)^2.80 |
| Maturity L50 / M | 180 mm / 0.30 yr⁻¹ |
| Depth (optimum) | 0–60 m (2–25) |
| Temperature (optimum; `temp-bottom`) | 22–32 °C (25–30) |
| Spawning (Jan–Dec) | 0 0 0 0.3 0.8 1 1 1 0.8 0.3 0 0 |
| Early life | 0.3 mm, 25 d, drift depth 10 m |
| Habitat (juvenile < 150 mm) | seagrass:20|sand:5 |
| Habitat (adult) | seagrass:10|sand:10|gravel:5 |
| Fisheries | commercial + recreational, harvest rate F = 0.20 yr⁻¹, minimum size 229 mm |

**Sources.** SEDAR 14: M; growth FishBase/SeaLifeBase (St. Croix, St. John; shell length); respiration: generic gastropod scaling (W^0.75, Q10 = 2; ~0.01 mg O2/g/h at 26 C, assumed); shell growth stops at maturity (flared lip); grazes algae and detritus on seagrass and sand. Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 14 (2007) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every Caribbean stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/Caribbean/QueenConch
```
