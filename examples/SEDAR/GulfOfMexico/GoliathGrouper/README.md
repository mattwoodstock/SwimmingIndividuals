# Goliath Grouper (*Epinephelus itajara*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 47 (2016)** (GMFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 2500 mm TL / 37 y |
| Growth (VB) | L∞ 2010 mm, K 0.126 yr⁻¹, t₀ -0.49 |
| Length–weight | W(g) = 0.0131 · L(cm)^3.056 |
| Maturity L50 / M | 1200 mm / 0.18 yr⁻¹ |
| Depth (optimum) | 0–100 m (5–40) |
| Temperature (optimum; `temp-bottom`) | 15–33 °C (20–30) |
| Spawning (Jan–Dec) | 0 0 0 0 0 0 0.6 1 0.8 0.2 0 0 |
| Early life | 2.0 mm, 40 d, drift depth 10 m |
| Habitat (juvenile < 1000 mm) | mangrove:40|seagrass:5 |
| Habitat (adult) | hard_bottom:10|coral_reef:10|artificial_reef:80|platform:50 |
| Fisheries | retention prohibited: bycatch with release mortality only |

**Sources.** SEDAR 47: M, max age, female maturity, spawning; growth and LW FishBase (eastern Gulf). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 47 (2016) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every GulfOfMexico stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/GoliathGrouper
```
