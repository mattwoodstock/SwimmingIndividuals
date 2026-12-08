# Red Snapper (*Lutjanus campechanus*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 74 (2023)** (GMFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 1000 mm FL / 57 y |
| Growth (VB) | L∞ 879 mm, K 0.132 yr⁻¹, t₀ -1.38 |
| Length–weight | W(g) = 0.0165 · L(cm)^2.99 |
| Maturity L50 / M | 283 mm / 0.104 yr⁻¹ |
| Depth (optimum) | 5–250 m (20–120) |
| Temperature (optimum; `temp-bottom`) | 12–33 °C (16–29) |
| Spawning (Jan–Dec) | 0 0 0.2 0.5 0.8 1 1 1 1 0.5 0.1 0 |
| Early life | 2.5 mm, 26 d, drift depth 20 m |
| Habitat (juvenile < 180 mm) | gravel:4|hard_bottom:4|sand:0.5|artificial_reef:40 |
| Habitat (adult) | hard_bottom:8|coral_reef:20|artificial_reef:120|platform:150 |
| Fisheries | commercial + recreational, harvest rate F = 0.08 yr⁻¹, minimum size 378 mm |

**Sources.** SEDAR 74: central-subregion growth, M, maturity, spawning; LW FishBase (Florida); size limit 16 in TL -> FL (SEDAR 74 FL = 0.926 MTL + 0.138). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 74 (2023) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

12 resource groups: the regional web, edited for this species (guild `reef_snapper` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Krill & Large Zooplankton, Benthic Crustaceans, Demersal Forage Fishes, Cephalopods, Clupeids (Menhaden-Sardine) |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Amberjack, Groupers, Coastal Sharks, Bottlenose Dolphin, Reef Snappers & Sea Basses |
| Predators of early life stages only | Clupeids (Menhaden-Sardine), Demersal Forage Fishes, Cephalopods |
| Competitors (groups holding the other stocks of its guild) | Reef Snappers & Sea Basses |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Reef Snappers & Sea Basses: vermilion snapper (0.06), gray snapper (0.05), lane snapper (0.03), mutton snapper (0.00143), yellowtail snapper (0.0108) t/km² (species_table.csv; total 0.1522).

**Diet sources.** Fish, crabs, shrimp, squid and (juveniles) zooplankton: red snapper (Szedlmayer & Lee 2004; Wells et al. 2008), gray and lane snapper (Starck & Schroeder 1971), mutton and yellowtail snapper (Randall 1967). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every GulfOfMexico stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/RedSnapper
```
