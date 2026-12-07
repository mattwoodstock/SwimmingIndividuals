# Common Bottlenose Dolphin (*Tursiops truncatus*) — US South Atlantic

Stock: **Western North Atlantic coastal and shelf stocks**. Status: MMPA (non-strategic shelf stocks; strategic bay, sound and estuary stocks). Group: cetacean.

| Input | Value |
|---|---|
| Maximum size / age | 3800 mm TL / 57 y |
| Size at birth / hatching | 1100 mm |
| Growth (VB) | L∞ 2550 mm, K 0.35 yr⁻¹, t₀ -2.0 |
| Length–weight | W(g) = 0.0385 · L(cm)^2.8 |
| Maturity / M | 2300 mm / 0.05 yr⁻¹ |
| Energetics | MR_type 2: mammal field metabolic rate 200 kcal kg^-0.75 d^-1 |
| Feeding | preys on Clupeids (Menhaden-Sardine), Demersal Forage Fishes, Cephalopods (prey/predator length 0.01–0.2) |
| Dives (day / night) | 2–30 m / 2–30 m; 2 min at depth, 1 min at the surface |
| Depth range (optimum) | 0–1000 m (5–100) |
| Temperature (optimum) | 10–34 °C (18–30) |
| Calving season (Jan–Dec) | 0 0 0.5 1 1 0.6 0.3 0.2 0.1 0 0 0 |
| Habitat | none (pelagic) |
| Human-caused mortality | Gillnet (0.2% per year, release mortality 50%); ShrimpTrawl (0.1% per year, release mortality 30%) |
| Biomass | 0.0043 t/km² over the domain |

**Sources.** NOAA SARs (coastal migratory + southern stocks ~20,000 animals -> ~4,000 t); growth Wells & Scott; FMR ~3x Kleiber; M/SI from SARs. Values marked as order-of-magnitude are placeholders for a stock assessment or survey estimate. See `examples/ProtectedSpecies/SOURCES.md` before research use; edit `examples/ProtectedSpecies/species_table.csv` and re-run `python3 examples/ProtectedSpecies/build_examples.py`.

Grid, habitat, food web and ocean forcing are those of the SEDAR SouthAtlantic examples (`examples/SEDAR/SouthAtlantic/data`); forcing is downloaded on first run.

```bash
julia run_scenario.jl examples/ProtectedSpecies/SouthAtlantic/CommonBottlenoseDolphin
```
