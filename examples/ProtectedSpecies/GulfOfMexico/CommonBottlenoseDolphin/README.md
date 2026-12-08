# Common Bottlenose Dolphin (*Tursiops truncatus*) — Gulf of Mexico (Gulf of America)

Stock: **Northern Gulf continental shelf and oceanic stocks**. Status: MMPA (non-strategic shelf stocks; strategic bay, sound and estuary stocks). Group: cetacean.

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
| Human-caused mortality | Gillnet (0.1% per year, release mortality 50%); ShrimpTrawl (0.1% per year, release mortality 30%) |
| Biomass | 0.008 t/km² over the domain |

**Sources.** NOAA marine mammal SAR (Gulf shelf stock ~63,000 animals; ~180 kg mean mass -> ~11,000 t); growth and maturity Wells & Scott; FMR ~3x Kleiber (FMR_coef 200 kcal kg^-0.75 d^-1); M/SI from SAR (~0.1%/yr). Values marked as order-of-magnitude are placeholders for a stock assessment or survey estimate. See `examples/ProtectedSpecies/SOURCES.md` before research use; edit `examples/ProtectedSpecies/species_table.csv` and re-run `python3 examples/ProtectedSpecies/build_examples.py`.

## Food web

11 resource groups: the regional web, edited for this species (guild `dolphin` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Clupeids (Menhaden-Sardine), Demersal Forage Fishes, Cephalopods |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Coastal Sharks, Large Sharks |
| Predators of early life stages only | none |
| Competitors (groups holding the other stocks of its guild) | shared prey only |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: removed Bottlenose Dolphin; added Large Sharks (library).

**Diet sources.** Bottlenose dolphins: sciaenids, clupeids, mullet and squid (Barros & Wells 1998); calves are taken by tiger and bull sharks (Heithaus 2001). The web's own dolphin group is removed so dolphins are not counted twice. Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

Grid, habitat, base food web and ocean forcing are those of the SEDAR GulfOfMexico examples (`examples/SEDAR/GulfOfMexico/data`); forcing is downloaded on first run.

```bash
julia run_scenario.jl examples/ProtectedSpecies/GulfOfMexico/CommonBottlenoseDolphin
```
