# Silk Snapper (*Lutjanus vivanus*) — Eastern Caribbean (US Caribbean: Puerto Rico & USVI)

Stock assessment: **SEDAR 26 (2011; Caribbean)** (CFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 943 mm TL / 29 y |
| Growth (VB) | L∞ 794 mm, K 0.1 yr⁻¹, t₀ -1.5 |
| Length–weight | W(g) = 0.026141 · L(cm)^2.781 |
| Maturity L50 / M | 500 mm / 0.14 yr⁻¹ |
| Depth (optimum) | 60–300 m (100–200) |
| Temperature (optimum; `temp-bottom`) | 14–30 °C (17–26) |
| Spawning (Jan–Dec) | 0.6 0.6 0.6 0.6 0.6 0.6 0.6 0.6 0.6 0.6 0.6 0.6 |
| Early life | 2.0 mm, 30 d, drift depth 20 m |
| Habitat (juvenile < 227 mm) | hard_bottom:3 |
| Habitat (adult) | hard_bottom:10|gravel:3 |
| Fisheries | commercial + recreational, harvest rate F = 0.10 yr⁻¹, minimum size 0 mm |

**Sources.** SEDAR 26: base growth (TL), L50; LW FishBase (St. Croix) converted to TL. Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 26 (2011; Caribbean) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

13 resource groups: the regional web, edited for this species (guild `deep_snapper` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Deep Demersal Fishes, Deep-water Squids, Benthic Crustaceans, Cephalopods, Krill & Large Zooplankton |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Barracuda, Lionfish (invasive), Reef Sharks, Reef Snappers & Sea Basses, Deep-water Squids |
| Predators of early life stages only | Clupeids & Sardines, Demersal Forage Fishes, Cephalopods, Deep Demersal Fishes |
| Competitors (groups holding the other stocks of its guild) | Reef Snappers & Sea Basses |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Reef Snappers & Sea Basses: yellowtail snapper (0.05), mutton snapper (0.01) t/km² (species_table.csv; total 0.06); added Deep Demersal Fishes (library); added Deep-water Squids (library).

**Diet sources.** Silk snapper: fishes, crustaceans and squid on deep shelf-edge reefs (Sylvester et al. 1980). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every Caribbean stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/Caribbean/SilkSnapper
```
