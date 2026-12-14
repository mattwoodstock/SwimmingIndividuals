# Vermilion Snapper (*Rhomboplites aurorubens*) — US South Atlantic

Stock assessment: **SEDAR 55 (2018)** (SAFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 716 mm TL / 19 y |
| Growth (VB) | L∞ 506 mm, K 0.12 yr⁻¹, t₀ -3.5 |
| Length–weight | W(g) = 0.021 · L(cm)^2.91 |
| Maturity L50 / M | 182 mm / 0.22 yr⁻¹ |
| Depth (optimum) | 15–200 m (40–100) |
| Temperature (optimum; `temp-bottom`) | 14–32 °C (18–28) |
| Spawning (Jan–Dec) | 0 0 0 0.5 1 1 1 1 0.6 0.2 0 0 |
| Early life | 2.0 mm, 30 d, drift depth 20 m |
| Habitat (juvenile < 136 mm) | hard_bottom:3|gravel:2 |
| Habitat (adult) | hard_bottom:8|coral_reef:6|artificial_reef:20 |
| Fisheries | commercial + recreational, harvest rate F = 0.15 yr⁻¹, minimum size 305 mm |

**Sources.** SEDAR 55: growth, LW, M, max age (TL); size limit 12 in TL. Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 55 (2018) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

13 resource groups: the regional web, edited for this species (guild `plankton_snapper` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Krill & Large Zooplankton, Clupeids (Menhaden-Sardine), Demersal Forage Fishes, Cephalopods |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Amberjack, Groupers, Coastal Sharks, Bottlenose Dolphin, Reef Snappers & Sea Basses |
| Predators of early life stages only | Clupeids (Menhaden-Sardine), Demersal Forage Fishes, Cephalopods, Offshore Small Pelagics |
| Competitors (groups holding the other stocks of its guild) | Reef Snappers & Sea Basses |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Reef Snappers & Sea Basses: red snapper (0.03), black sea bass (0.05), mutton snapper (0.01), yellowtail snapper (0.05) t/km² (species_table.csv; total 0.14); added Offshore Small Pelagics (library).

**Diet sources.** Vermilion snapper feed in the water column on zooplankton, small fishes and squid (Grimes 1979; Sedberry & Cuellar 1993). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every SouthAtlantic stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/SouthAtlantic/VermilionSnapper
```
