# Yellowtail Snapper (*Ocyurus chrysurus*) — Eastern Caribbean (US Caribbean: Puerto Rico & USVI)

Stock assessment: **SEDAR 84 (2025; PR/STT/STX)** (CFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 860 mm FL / 17 y |
| Growth (VB) | L∞ 508 mm, K 0.12 yr⁻¹, t₀ -2.73 |
| Length–weight | W(g) = 0.029259 · L(cm)^2.864 |
| Maturity L50 / M | 194 mm / 0.32 yr⁻¹ |
| Depth (optimum) | 2–70 m (10–40) |
| Temperature (optimum; `temp-bottom`) | 20–32 °C (24–29) |
| Spawning (Jan–Dec) | 0.3 0.6 1 1 1 1 0.8 0.5 0.3 0.3 0.3 0.3 |
| Early life | 2.0 mm, 30 d, drift depth 10 m |
| Habitat (juvenile < 120 mm) | seagrass:15|mangrove:10 |
| Habitat (adult) | coral_reef:20|hard_bottom:8 |
| Fisheries | commercial + recreational, harvest rate F = 0.15 yr⁻¹, minimum size 248 mm |

**Sources.** SEDAR 84: growth, LW, L50, max age; M = 5.4/tmax; size limit 12 in TL -> FL (SEDAR 96 conversion). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 84 (2025; PR/STT/STX) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

11 resource groups: the regional web, edited for this species (guild `reef_snapper` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Krill & Large Zooplankton, Benthic Crustaceans, Demersal Forage Fishes, Cephalopods, Clupeids & Sardines |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Barracuda, Lionfish (invasive), Reef Sharks, Reef Snappers & Sea Basses |
| Predators of early life stages only | Clupeids & Sardines, Demersal Forage Fishes, Cephalopods |
| Competitors (groups holding the other stocks of its guild) | Reef Snappers & Sea Basses |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Reef Snappers & Sea Basses: mutton snapper (0.01), silk snapper (0.01) t/km² (species_table.csv; total 0.02).

**Diet sources.** Fish, crabs, shrimp, squid and (juveniles) zooplankton: red snapper (Szedlmayer & Lee 2004; Wells et al. 2008), gray and lane snapper (Starck & Schroeder 1971), mutton and yellowtail snapper (Randall 1967). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every Caribbean stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/Caribbean/YellowtailSnapper
```
