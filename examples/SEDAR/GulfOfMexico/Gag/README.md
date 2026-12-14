# Gag (*Mycteroperca microlepis*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 72 (2021)** (GMFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 1392 mm FL / 33 y |
| Growth (VB) | L∞ 1272 mm, K 0.141 yr⁻¹, t₀ -0.331 |
| Length–weight | W(g) = 0.00875 · L(cm)^3.08 |
| Maturity L50 / M | 572 mm / 0.159 yr⁻¹ |
| Depth (optimum) | 2–150 m (20–80) |
| Temperature (optimum; `temp-bottom`) | 10–31 °C (15–27) |
| Spawning (Jan–Dec) | 0.6 1 1 0.5 0 0 0 0 0 0 0 0.2 |
| Early life | 2.0 mm, 45 d, drift depth 10 m |
| Habitat (juvenile < 288 mm) | seagrass:30|hard_bottom:3 |
| Habitat (adult) | hard_bottom:8|coral_reef:10|artificial_reef:40|platform:30 |
| Fisheries | commercial + recreational, harvest rate F = 0.10 yr⁻¹, minimum size 586 mm |

**Sources.** SEDAR 72: growth, LW (gutted), M, max age, A50 3.9 -> L50; LW whole weight from SEDAR 72 SS inputs (8.75e-6 kg, 3.08). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 72 (2021) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

11 resource groups: the regional web, edited for this species (guild `shallow_grouper` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Demersal Forage Fishes, Clupeids (Menhaden-Sardine), Cephalopods, Benthic Crustaceans |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Amberjack, Groupers, Coastal Sharks, Bottlenose Dolphin |
| Predators of early life stages only | Clupeids (Menhaden-Sardine), Demersal Forage Fishes, Cephalopods |
| Competitors (groups holding the other stocks of its guild) | Groupers |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: Groupers: biomass 0.1 → 0.08 t/km² (the modelled gag taken out).

**Diet sources.** Gag, scamp, black grouper and red hind: mainly fishes, with crabs and squid (Randall 1967; Weaver 1996; Mullaney 1994). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every GulfOfMexico stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/Gag
```
