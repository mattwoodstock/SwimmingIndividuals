# Spiny Lobster (*Panulirus argus*) — Eastern Caribbean (US Caribbean: Puerto Rico & USVI)

Stock assessment: **SEDAR 91 (2025; PR/STT/STX)** (CFMC). Group: invertebrate.

| Input | Value |
|---|---|
| Maximum size / age | 230 mm CL / 16 y |
| Growth (VB) | L∞ 183 mm, K 0.24 yr⁻¹, t₀ 0.44 |
| Length–weight | W(g) = 1.4112 · L(cm)^2.764 |
| Maturity L50 / M | 91 mm / 0.34 yr⁻¹ |
| Depth (optimum) | 0–90 m (2–30) |
| Temperature (optimum; `temp-bottom`) | 18–33 °C (24–30) |
| Spawning (Jan–Dec) | 0.3 0.6 1 1 1 0.8 0.5 0.3 0.3 0.3 0.3 0.3 |
| Early life | 1.5 mm, 200 d, drift depth 50 m |
| Habitat (juvenile < 50 mm) | hard_bottom:20|seagrass:5|gravel:5 |
| Habitat (adult) | coral_reef:30|hard_bottom:20 |
| Fisheries | commercial + recreational, harvest rate F = 0.30 yr⁻¹, minimum size 89 mm |

**Sources.** SEDAR 57/91: growth (carapace length), M, max age, L50; LW SeaLifeBase (Cuba); respiration: decapod mass-temperature model of Crear & Forteath (2000, Panulirus cygnus): log10 MO2 = 0.814 log10 W + 0.051 T - 2.075 (mg O2/h); molting growth with ~7% carapace increment per molt. Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 91 (2025; PR/STT/STX) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every Caribbean stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/Caribbean/SpinyLobster
```
