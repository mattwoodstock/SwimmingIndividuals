# Black Grouper (*Mycteroperca bonaci*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 19 (2010; Gulf & South Atlantic)** (GMFMC and SAFMC). Group: reef fish.

**Jointly assessed stock.** SEDAR 19 (2010; Gulf & South Atlantic) assesses black grouper as one stock for the Gulf and South Atlantic councils. This example models the Gulf of Mexico (Gulf of America) part (50% of the stock; see Sources for how the share was set). Its `Biomass` (0.00325 t/km² over this domain) is that share of the stock biomass, so the two examples add up to the whole stock. The US South Atlantic part is [`../../SouthAtlantic/BlackGrouper`](../../SouthAtlantic/BlackGrouper). Life history is the same in both; habitat, closures and fishery zones are regional.

| Input | Value |
|---|---|
| Maximum size / age | 1500 mm TL / 33 y |
| Growth (VB) | L∞ 1334 mm, K 0.1432 yr⁻¹, t₀ -0.903 |
| Length–weight | W(g) = 0.0104 · L(cm)^3.09 |
| Maturity L50 / M | 856 mm / 0.164 yr⁻¹ |
| Depth (optimum) | 2–100 m (20–60) |
| Temperature (optimum; `temp-bottom`) | 16–32 °C (20–29) |
| Spawning (Jan–Dec) | 1 1 1 0.5 0 0 0 0 0 0 0 0.5 |
| Early life | 2.0 mm, 40 d, drift depth 10 m |
| Habitat (juvenile < 300 mm) | seagrass:10|hard_bottom:5 |
| Habitat (adult) | hard_bottom:8|coral_reef:15|artificial_reef:20 |
| Fisheries | commercial + recreational, harvest rate F = 0.10 yr⁻¹, minimum size 610 mm |

**Sources.** SEDAR 19: growth, max age; M = 5.4/tmax; LW FishBase (Campeche Bank, n=572); L50 856 mm TL (SEDAR 19); one stock for both councils (SEDAR 19); regional split of the stock not given in the assessment, 50/50 assumed. Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 19 (2010; Gulf & South Atlantic) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

11 resource groups: the regional web, edited for this species (guild `shallow_grouper` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Demersal Forage Fishes, Clupeids (Menhaden-Sardine), Cephalopods, Benthic Crustaceans |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Amberjack, Groupers, Coastal Sharks, Bottlenose Dolphin |
| Predators of early life stages only | Clupeids (Menhaden-Sardine), Demersal Forage Fishes, Cephalopods |
| Competitors (groups holding the other stocks of its guild) | Groupers |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: Groupers: biomass 0.1 → 0.09675 t/km² (the modelled black grouper taken out).

**Diet sources.** Gag, scamp, black grouper and red hind: mainly fishes, with crabs and squid (Randall 1967; Weaver 1996; Mullaney 1994). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every GulfOfMexico stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/BlackGrouper
```
