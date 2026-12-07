# Red Snapper (*Lutjanus campechanus*) — US South Atlantic

Stock assessment: **SEDAR 73 (2021)** (SAFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 1099 mm TL / 51 y |
| Growth (VB) | L∞ 911 mm, K 0.24 yr⁻¹, t₀ -0.33 |
| Length–weight | W(g) = 0.012644 · L(cm)^2.95 |
| Maturity L50 / M | 326 mm / 0.11 yr⁻¹ |
| Depth (optimum) | 5–250 m (20–120) |
| Temperature (optimum; `temp-bottom`) | 12–33 °C (16–29) |
| Spawning (Jan–Dec) | 0 0 0 0 0.5 1 1 1 0.6 0.1 0 0 |
| Early life | 2.5 mm, 26 d, drift depth 20 m |
| Habitat (juvenile < 198 mm) | gravel:4|hard_bottom:4|sand:0.5 |
| Habitat (adult) | hard_bottom:8|coral_reef:10|artificial_reef:40 |
| Fisheries | commercial + recreational, harvest rate F = 0.06 yr⁻¹, minimum size none mm |

**Sources.** SEDAR 73 / SEDAR 90 data workshop: growth, M, max age, L50 (TL); no minimum size (SAFMC Amendment 17A); 1 fish bag. Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 73 (2021) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every SouthAtlantic stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/RedSnapper
```
