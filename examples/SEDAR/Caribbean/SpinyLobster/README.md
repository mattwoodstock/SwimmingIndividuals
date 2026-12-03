# Spiny Lobster (*Panulirus argus*) — Eastern Caribbean (US Caribbean: Puerto Rico & USVI)

Stock assessment: **SEDAR 57 (2019; PR/STT/STX)** (CFMC). Group: invertebrate.

| Input | Value |
|---|---|
| Maximum size / age | 230 mm CL / 20 y |
| Growth (VB) | L∞ 190 mm, K 0.20 yr⁻¹, t₀ 0.0 |
| Length–weight | W(g) = 1.58 · L(cm)^2.80 |
| Maturity L50 / M | 80 mm / 0.34 yr⁻¹ |
| Depth (optimum) | 0–90 m (2–30) |
| Temperature (optimum; `temp-bottom`) | 18–33 °C (24–30) |
| Spawning (Jan–Dec) | 0.3 0.6 1 1 1 0.8 0.5 0.3 0.3 0.3 0.3 0.3 |
| Early life | 1.5 mm, 200 d, drift depth 50 m |
| Habitat (juvenile < 50 mm) | hard_bottom:20|seagrass:5|gravel:5 |
| Habitat (adult) | coral_reef:30|hard_bottom:20 |
| Fisheries | commercial + recreational, harvest rate F = 0.30 yr⁻¹, minimum size 89 mm |

**All values are approximate demonstration values compiled from the general literature. Check every value against SEDAR 57 (2019; PR/STT/STX) before research use** (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every Caribbean stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/Caribbean/SpinyLobster
```
