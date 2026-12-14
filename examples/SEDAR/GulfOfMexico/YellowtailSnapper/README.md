# Yellowtail Snapper (*Ocyurus chrysurus*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 96 (2025; SE US)** (GMFMC and SAFMC). Group: reef fish.

**Jointly assessed stock.** SEDAR 96 (2025; SE US) assesses yellowtail snapper as one stock for the Gulf and South Atlantic councils. This example models the Gulf of Mexico (Gulf of America) part (25% of the stock; see Sources for how the share was set). Its `Biomass` (0.0108 t/km² over this domain) is that share of the stock biomass, so the two examples add up to the whole stock. The US South Atlantic part is [`../../SouthAtlantic/YellowtailSnapper`](../../SouthAtlantic/YellowtailSnapper). Life history is the same in both; habitat, closures and fishery zones are regional.

| Input | Value |
|---|---|
| Maximum size / age | 860 mm FL / 20 y |
| Growth (VB) | L∞ 423 mm, K 0.207 yr⁻¹, t₀ -1.636 |
| Length–weight | W(g) = 0.02574 · L(cm)^2.88 |
| Maturity L50 / M | 200 mm / 0.223 yr⁻¹ |
| Depth (optimum) | 2–70 m (10–40) |
| Temperature (optimum; `temp-bottom`) | 18–32 °C (22–29) |
| Spawning (Jan–Dec) | 0 0 0 0.6 1 1 1 0.6 0 0 0 0 |
| Early life | 2.0 mm, 30 d, drift depth 10 m |
| Habitat (juvenile < 120 mm) | seagrass:15|mangrove:10 |
| Habitat (adult) | coral_reef:20|hard_bottom:8|artificial_reef:10 |
| Fisheries | commercial + recreational, harvest rate F = 0.15 yr⁻¹, minimum size 248 mm |

**Sources.** SEDAR 64/96: growth, LW, M, max age; size limit 12 in TL -> FL (SEDAR 96 FL = 12.66 + 0.7711 TLmax); one stock for both councils: ABC apportioned 75% South Atlantic, 25% Gulf (SEDAR 96). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 96 (2025; SE US) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

12 resource groups: the regional web, edited for this species (guild `reef_snapper` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Krill & Large Zooplankton, Benthic Crustaceans, Demersal Forage Fishes, Cephalopods, Clupeids (Menhaden-Sardine) |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Amberjack, Groupers, Coastal Sharks, Bottlenose Dolphin, Reef Snappers & Sea Basses |
| Predators of early life stages only | Clupeids (Menhaden-Sardine), Demersal Forage Fishes, Cephalopods |
| Competitors (groups holding the other stocks of its guild) | Reef Snappers & Sea Basses |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Reef Snappers & Sea Basses: red snapper (0.05), vermilion snapper (0.06), gray snapper (0.05), lane snapper (0.03), mutton snapper (0.00143) t/km² (species_table.csv; total 0.1914).

**Diet sources.** Fish, crabs, shrimp, squid and (juveniles) zooplankton: red snapper (Szedlmayer & Lee 2004; Wells et al. 2008), gray and lane snapper (Starck & Schroeder 1971), mutton and yellowtail snapper (Randall 1967). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every GulfOfMexico stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/YellowtailSnapper
```
