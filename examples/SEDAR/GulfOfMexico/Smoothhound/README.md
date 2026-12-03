# Smoothhound (*Mustelus sinusmexicanus (Gulf smoothhound complex)*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 39 (2015; Gulf stock)** (NOAA HMS). Group: HMS shark.

| Input | Value |
|---|---|
| Maximum size / age | 1400 mm TL / 10 y |
| Growth (VB) | L∞ 1200 mm, K 0.30 yr⁻¹, t₀ -1.5 |
| Length–weight | W(g) = 0.0040 · L(cm)^3.10 |
| Maturity L50 / M | 750 mm / 0.25 yr⁻¹ |
| Depth (optimum) | 30–400 m (50–250) |
| Temperature (optimum; `temp-bottom`) | 12–30 °C (15–25) |
| Spawning (Jan–Dec) | 0 0 0.6 1 1 0.6 0 0 0 0 0 0 |
| Early life | 300 mm, 1 d, drift depth 0 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | commercial + recreational, harvest rate F = 0.05 yr⁻¹, minimum size 0 mm |

**All values are approximate demonstration values compiled from the general literature. Check every value against SEDAR 39 (2015; Gulf stock) before research use** (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every GulfOfMexico stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/Smoothhound
```
