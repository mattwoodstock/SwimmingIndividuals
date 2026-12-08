# Red Hind (*Epinephelus guttatus*) — Eastern Caribbean (US Caribbean: Puerto Rico & USVI)

Stock assessment: **SEDAR 35 (2014)** (CFMC). Group: reef fish.

| Input | Value |
|---|---|
| Maximum size / age | 760 mm TL / 22 y |
| Growth (VB) | L∞ 515 mm, K 0.101 yr⁻¹, t₀ -2.944 |
| Length–weight | W(g) = 0.0118 · L(cm)^3.05 |
| Maturity L50 / M | 250 mm / 0.21 yr⁻¹ |
| Depth (optimum) | 2–100 m (10–60) |
| Temperature (optimum; `temp-bottom`) | 20–32 °C (24–29) |
| Spawning (Jan–Dec) | 1 1 0.3 0 0 0 0 0 0 0 0 0.6 |
| Early life | 1.5 mm, 40 d, drift depth 10 m |
| Habitat (juvenile < 150 mm) | seagrass:5|hard_bottom:5 |
| Habitat (adult) | coral_reef:20|hard_bottom:10 |
| Fisheries | commercial + recreational, harvest rate F = 0.15 yr⁻¹, minimum size 0 mm |

**Sources.** SEDAR 35: growth (Sadovy et al., Puerto Rico), M from tmax 18-22 (Hewitt & Hoenig). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 35 (2014) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

10 resource groups: the regional web, edited for this species (guild `shallow_grouper` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Demersal Forage Fishes, Clupeids & Sardines, Cephalopods, Benthic Crustaceans |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Barracuda, Lionfish (invasive), Reef Sharks |
| Predators of early life stages only | Clupeids & Sardines, Demersal Forage Fishes, Cephalopods |
| Competitors (groups holding the other stocks of its guild) | shared prey only |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

**Diet sources.** Gag, scamp, black grouper and red hind: mainly fishes, with crabs and squid (Randall 1967; Weaver 1996; Mullaney 1994). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every Caribbean stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/Caribbean/RedHind
```
