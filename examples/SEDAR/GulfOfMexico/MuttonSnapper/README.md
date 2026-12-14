# Mutton Snapper (*Lutjanus analis*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 79 (2023; Gulf & South Atlantic)** (GMFMC and SAFMC). Group: reef fish.

**Jointly assessed stock.** SEDAR 79 (2023; Gulf & South Atlantic) assesses mutton snapper as one stock for the Gulf and South Atlantic councils. This example models the Gulf of Mexico (Gulf of America) part (18% of the stock; see Sources for how the share was set). Its `Biomass` (0.00143 t/km² over this domain) is that share of the stock biomass, so the two examples add up to the whole stock. The US South Atlantic part is [`../../SouthAtlantic/MuttonSnapper`](../../SouthAtlantic/MuttonSnapper). Life history is the same in both; habitat, closures and fishery zones are regional.

| Input | Value |
|---|---|
| Maximum size / age | 926 mm TL / 42 y |
| Growth (VB) | L∞ 847 mm, K 0.163 yr⁻¹, t₀ -1.115 |
| Length–weight | W(g) = 0.00663 · L(cm)^3.16 |
| Maturity L50 / M | 422 mm / 0.129 yr⁻¹ |
| Depth (optimum) | 2–120 m (15–60) |
| Temperature (optimum; `temp-bottom`) | 16–32 °C (20–29) |
| Spawning (Jan–Dec) | 0 0 0.1 0.7 1 1 0.6 0.2 0.1 0 0 0 |
| Early life | 2.0 mm, 30 d, drift depth 10 m |
| Habitat (juvenile < 200 mm) | seagrass:20|mangrove:10 |
| Habitat (adult) | hard_bottom:8|coral_reef:15|artificial_reef:20 |
| Fisheries | commercial + recreational, harvest rate F = 0.10 yr⁻¹, minimum size 457 mm |

**Sources.** SEDAR 79: growth (TL), LW (TLmax), L50 422 mm TL, max age 42, M = 5.4/tmax (longevity estimate), spawning (core Apr-Jul); size limit 18 in TL; one stock for both councils: ABC apportioned 82% South Atlantic, 18% Gulf (SEDAR 79). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 79 (2023; Gulf & South Atlantic) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

12 resource groups: the regional web, edited for this species (guild `reef_snapper` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Krill & Large Zooplankton, Benthic Crustaceans, Demersal Forage Fishes, Cephalopods, Clupeids (Menhaden-Sardine) |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Amberjack, Groupers, Coastal Sharks, Bottlenose Dolphin, Reef Snappers & Sea Basses |
| Predators of early life stages only | Clupeids (Menhaden-Sardine), Demersal Forage Fishes, Cephalopods |
| Competitors (groups holding the other stocks of its guild) | Reef Snappers & Sea Basses |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Reef Snappers & Sea Basses: red snapper (0.05), vermilion snapper (0.06), gray snapper (0.05), lane snapper (0.03), yellowtail snapper (0.0108) t/km² (species_table.csv; total 0.2008).

**Diet sources.** Fish, crabs, shrimp, squid and (juveniles) zooplankton: red snapper (Szedlmayer & Lee 2004; Wells et al. 2008), gray and lane snapper (Starck & Schroeder 1971), mutton and yellowtail snapper (Randall 1967). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every GulfOfMexico stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/MuttonSnapper
```
