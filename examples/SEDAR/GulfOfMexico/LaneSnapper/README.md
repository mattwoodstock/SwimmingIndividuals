# Lane Snapper (*Lutjanus synagris*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 49 (2016)** (GMFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 600 mm FL / 19 y |
| Growth (VB) | L∞ 449 mm, K 0.17 yr⁻¹, t₀ -1.3 |
| Length–weight | W(g) = 0.0170 · L(cm)^2.95 |
| Maturity L50 / M | 200 mm / 0.33 yr⁻¹ |
| Depth (optimum) | 0–130 m (10–70) |
| Temperature (optimum; `temp-bottom`) | 15–33 °C (20–30) |
| Spawning (Jan–Dec) | 0 0 0.3 0.7 1 1 1 0.8 0.4 0 0 0 |
| Early life | 2.0 mm, 25 d, drift depth 10 m |
| Habitat (juvenile < 120 mm) | seagrass:10|sand:1|hard_bottom:2 |
| Habitat (adult) | hard_bottom:5|coral_reef:6|artificial_reef:10 |
| Fisheries | commercial + recreational, harvest rate F = 0.15 yr⁻¹, minimum size 183 mm |

**Sources.** SEDAR 49: growth, M, max age; t0 and LW unchanged (not reported); size limit 8 in TL -> FL (x0.9). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 49 (2016) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

12 resource groups: the regional web, edited for this species (guild `reef_snapper` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Krill & Large Zooplankton, Benthic Crustaceans, Demersal Forage Fishes, Cephalopods, Clupeids (Menhaden-Sardine) |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Amberjack, Groupers, Coastal Sharks, Bottlenose Dolphin, Reef Snappers & Sea Basses |
| Predators of early life stages only | Clupeids (Menhaden-Sardine), Demersal Forage Fishes, Cephalopods |
| Competitors (groups holding the other stocks of its guild) | Reef Snappers & Sea Basses |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Reef Snappers & Sea Basses: red snapper (0.05), vermilion snapper (0.06), gray snapper (0.05), mutton snapper (0.00143), yellowtail snapper (0.0108) t/km² (species_table.csv; total 0.1722).

**Diet sources.** Fish, crabs, shrimp, squid and (juveniles) zooplankton: red snapper (Szedlmayer & Lee 2004; Wells et al. 2008), gray and lane snapper (Starck & Schroeder 1971), mutton and yellowtail snapper (Randall 1967). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every GulfOfMexico stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/LaneSnapper
```
