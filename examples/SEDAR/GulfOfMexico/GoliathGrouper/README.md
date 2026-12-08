# Goliath Grouper (*Epinephelus itajara*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 47 (2016)** (GMFMC and SAFMC). Group: reef fish.

**Jointly assessed stock.** SEDAR 47 (2016) assesses goliath grouper as one stock for the Gulf and South Atlantic councils. This example models the Gulf of Mexico (Gulf of America) part (50% of the stock; see Sources for how the share was set). Its `Biomass` (0.005 t/km² over this domain) is that share of the stock biomass, so the two examples add up to the whole stock. The US South Atlantic part is [`../../SouthAtlantic/GoliathGrouper`](../../SouthAtlantic/GoliathGrouper). Life history is the same in both; habitat, closures and fishery zones are regional.

| Input | Value |
|---|---|
| Maximum size / age | 2500 mm TL / 37 y |
| Growth (VB) | L∞ 2010 mm, K 0.126 yr⁻¹, t₀ -0.49 |
| Length–weight | W(g) = 0.0131 · L(cm)^3.056 |
| Maturity L50 / M | 1200 mm / 0.18 yr⁻¹ |
| Depth (optimum) | 0–100 m (5–40) |
| Temperature (optimum; `temp-bottom`) | 15–33 °C (20–30) |
| Spawning (Jan–Dec) | 0 0 0 0 0 0 0.6 1 0.8 0.2 0 0 |
| Early life | 2.0 mm, 40 d, drift depth 10 m |
| Habitat (juvenile < 1000 mm) | mangrove:40|seagrass:5 |
| Habitat (adult) | hard_bottom:10|coral_reef:10|artificial_reef:80|platform:50 |
| Fisheries | retention prohibited: bycatch with release mortality only |

**Sources.** SEDAR 47: M, max age, female maturity, spawning; growth and LW FishBase (eastern Gulf); one stock for both councils (SEDAR 47, southeastern US); regional split not given, 50/50 assumed. Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 47 (2016) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

12 resource groups: the regional web, edited for this species (guild `goliath_grouper` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Benthic Crustaceans, Demersal Forage Fishes, Cephalopods, Snails & Bivalves |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Coastal Sharks, Bottlenose Dolphin |
| Predators of early life stages only | Clupeids (Menhaden-Sardine), Demersal Forage Fishes, Cephalopods, Jacks & Amberjack, Groupers |
| Competitors (groups holding the other stocks of its guild) | Groupers |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: Groupers: biomass 0.1 → 0.095 t/km² (the modelled goliath grouper taken out); added Snails & Bivalves (library).

**Diet sources.** Goliath grouper: mostly crustaceans (spiny lobster, crabs) and slow fishes (Randall 1967; Koenig & Coleman 2009). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every GulfOfMexico stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/GoliathGrouper
```
