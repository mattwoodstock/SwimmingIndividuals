# Spiny Lobster (*Panulirus argus*) — Gulf of Mexico (Gulf of America)

Stock assessment: **FWC SEDAR 8 update (2010)** (GMFMC and SAFMC). Group: invertebrate.

**Jointly assessed stock.** FWC SEDAR 8 update (2010) assesses spiny lobster as one stock for the Gulf and South Atlantic councils. This example models the Gulf of Mexico (Gulf of America) part (50% of the stock; see Sources for how the share was set). Its `Biomass` (0.0325 t/km² over this domain) is that share of the stock biomass, so the two examples add up to the whole stock. The US South Atlantic part is [`../../SouthAtlantic/SpinyLobster`](../../SouthAtlantic/SpinyLobster). Life history is the same in both; habitat, closures and fishery zones are regional.

| Input | Value |
|---|---|
| Maximum size / age | 230 mm CL / 16 y |
| Growth (VB) | L∞ 183 mm, K 0.24 yr⁻¹, t₀ 0.44 |
| Length–weight | W(g) = 1.4112 · L(cm)^2.764 |
| Maturity L50 / M | 85 mm / 0.34 yr⁻¹ |
| Depth (optimum) | 0–90 m (2–30) |
| Temperature (optimum; `temp-bottom`) | 16–33 °C (22–30) |
| Spawning (Jan–Dec) | 0 0 0.5 1 1 1 0.8 0.5 0.3 0 0 0 |
| Early life | 1.5 mm, 200 d, drift depth 50 m |
| Habitat (juvenile < 50 mm) | hard_bottom:20|seagrass:5|gravel:5 |
| Habitat (adult) | coral_reef:30|hard_bottom:20|artificial_reef:10 |
| Fisheries | commercial + recreational, harvest rate F = 0.30 yr⁻¹, minimum size 76 mm |

**Sources.** Growth, M, max age from SEDAR 57/91 (carapace length); L50 FishBase (Dry Tortugas); LW SeaLifeBase (Cuba); one stock for both councils (Gulf and South Atlantic spiny lobster FMP); regional split not given, 50/50 assumed; respiration: decapod mass-temperature model of Crear & Forteath (2000, Panulirus cygnus): log10 MO2 = 0.814 log10 W + 0.051 T - 2.075 (mg O2/h); molting growth with ~7% carapace increment per molt. Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against FWC SEDAR 8 update (2010) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

The environment, habitat, fishery zones and food web are shared by every GulfOfMexico stock (`../data/`). Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/SpinyLobster
```
