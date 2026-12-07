# Vermilion Snapper (*Rhomboplites aurorubens*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 67 (2020)** (GMFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 630 mm FL / 26 y |
| Growth (VB) | L∞ 344 mm, K 0.325 yr⁻¹, t₀ -0.795 |
| Length–weight | W(g) = 0.021922 · L(cm)^2.916 |
| Maturity L50 / M | 141 mm / 0.25 yr⁻¹ |
| Depth (optimum) | 15–200 m (40–100) |
| Temperature (optimum; `temp-bottom`) | 14–32 °C (18–28) |
| Spawning (Jan–Dec) | 0 0 0.3 0.6 1 1 1 1 0.6 0.3 0 0 |
| Early life | 2.0 mm, 30 d, drift depth 20 m |
| Habitat (juvenile < 120 mm) | hard_bottom:3|gravel:2 |
| Habitat (adult) | hard_bottom:8|coral_reef:6|artificial_reef:20|platform:20 |
| Fisheries | commercial + recreational, harvest rate F = 0.15 yr⁻¹, minimum size 245 mm |

**Sources.** SEDAR 67: growth, LW, M, spawning; L50 14.1 cm FL (SEDAR 67 Table 2); size limit 10 in TL -> FL (SEDAR 67 FL = 0.8876 TL + 1.98). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 67 (2020) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every GulfOfMexico stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/VermilionSnapper
```
