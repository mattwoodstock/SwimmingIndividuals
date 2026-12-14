# Gray Snapper (*Lutjanus griseus*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 75 (2022)** (GMFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 837 mm FL / 28 y |
| Growth (VB) | L∞ 610 mm, K 0.11 yr⁻¹, t₀ -1.47 |
| Length–weight | W(g) = 0.0143 · L(cm)^3.02 |
| Maturity L50 / M | 270 mm / 0.19 yr⁻¹ |
| Depth (optimum) | 0–120 m (5–50) |
| Temperature (optimum; `temp-bottom`) | 14–34 °C (20–30) |
| Spawning (Jan–Dec) | 0 0 0 0 0.5 1 1 1 0.5 0 0 0 |
| Early life | 2.0 mm, 30 d, drift depth 10 m |
| Habitat (juvenile < 188 mm) | seagrass:20|mangrove:30|hard_bottom:3 |
| Habitat (adult) | hard_bottom:8|coral_reef:10|artificial_reef:30|platform:30 |
| Fisheries | commercial + recreational, harvest rate F = 0.12 yr⁻¹, minimum size 239 mm |

**Sources.** SEDAR 75: growth, LW, maturity, max age, spawning; M = 5.4/tmax (Hamel & Cope 2022). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 75 (2022) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

12 resource groups: the regional web, edited for this species (guild `reef_snapper` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Krill & Large Zooplankton, Benthic Crustaceans, Demersal Forage Fishes, Cephalopods, Clupeids (Menhaden-Sardine) |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Amberjack, Groupers, Coastal Sharks, Bottlenose Dolphin, Reef Snappers & Sea Basses |
| Predators of early life stages only | Clupeids (Menhaden-Sardine), Demersal Forage Fishes, Cephalopods |
| Competitors (groups holding the other stocks of its guild) | Reef Snappers & Sea Basses |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Reef Snappers & Sea Basses: red snapper (0.05), vermilion snapper (0.06), lane snapper (0.03), mutton snapper (0.00143), yellowtail snapper (0.0108) t/km² (species_table.csv; total 0.1522).

**Diet sources.** Fish, crabs, shrimp, squid and (juveniles) zooplankton: red snapper (Szedlmayer & Lee 2004; Wells et al. 2008), gray and lane snapper (Starck & Schroeder 1971), mutton and yellowtail snapper (Randall 1967). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every GulfOfMexico stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/GraySnapper
```
