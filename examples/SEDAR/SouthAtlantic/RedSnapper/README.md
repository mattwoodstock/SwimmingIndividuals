# Red Snapper (*Lutjanus campechanus*) — US South Atlantic

Stock assessment: **SEDAR 73 (2021)** (SAFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 1099 mm TL / 51 y |
| Growth (VB) | L∞ 911 mm, K 0.24 yr⁻¹, t₀ -0.33 |
| Length–weight | W(g) = 0.012644 · L(cm)^2.95 |
| Maturity L50 / M | 326 mm / 0.11 yr⁻¹ |
| Depth (optimum) | 5–250 m (20–120) |
| Temperature (optimum; `temp-bottom`) | 12–33 °C (16–29) |
| Spawning (Jan–Dec) | 0 0 0 0 0.5 1 1 1 0.6 0.1 0 0 |
| Early life | 2.5 mm, 26 d, drift depth 20 m |
| Habitat (juvenile < 198 mm) | gravel:4|hard_bottom:4|sand:0.5 |
| Habitat (adult) | hard_bottom:8|coral_reef:10|artificial_reef:40 |
| Fisheries | commercial + recreational, harvest rate F = 0.06 yr⁻¹, minimum size none mm |

**Sources.** SEDAR 73 / SEDAR 90 data workshop: growth, M, max age, L50 (TL); no minimum size (SAFMC Amendment 17A); 1 fish bag. Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 73 (2021) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

12 resource groups: the regional web, edited for this species (guild `reef_snapper` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Krill & Large Zooplankton, Benthic Crustaceans, Demersal Forage Fishes, Cephalopods, Clupeids (Menhaden-Sardine) |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Amberjack, Groupers, Coastal Sharks, Bottlenose Dolphin, Reef Snappers & Sea Basses |
| Predators of early life stages only | Clupeids (Menhaden-Sardine), Demersal Forage Fishes, Cephalopods |
| Competitors (groups holding the other stocks of its guild) | Reef Snappers & Sea Basses |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Reef Snappers & Sea Basses: vermilion snapper (0.05), black sea bass (0.05), mutton snapper (0.01), yellowtail snapper (0.05) t/km² (species_table.csv; total 0.16).

**Diet sources.** Fish, crabs, shrimp, squid and (juveniles) zooplankton: red snapper (Szedlmayer & Lee 2004; Wells et al. 2008), gray and lane snapper (Starck & Schroeder 1971), mutton and yellowtail snapper (Randall 1967). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every SouthAtlantic stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/RedSnapper
```
