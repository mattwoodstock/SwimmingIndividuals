# Hawksbill Sea Turtle (*Eretmochelys imbricata*) — Eastern Caribbean (US Caribbean: Puerto Rico & USVI)

Stock: **Caribbean (Puerto Rico & USVI)**. Status: ESA endangered. Group: sea turtle.

| Input | Value |
|---|---|
| Maximum size / age | 950 mm SCL / 50 y |
| Size at birth / hatching | 42 mm |
| Growth (VB) | L∞ 850 mm, K 0.1 yr⁻¹, t₀ -0.51 |
| Length–weight | W(g) = 0.217 · L(cm)^2.86 |
| Maturity / M | 750 mm / 0.1 yr⁻¹ |
| Energetics | MR_type 6: reptile resting metabolism R = 0.394 · W^0.83 · e^(0.0916 T) (mg O2/day) |
| Feeding | preys on Sponges, Krill & Large Zooplankton (prey/predator length 0.02–0.5); grazes coral_reef, hard_bottom at up to 0.02 g/g/day (1500 J/g, egestion 0.35) |
| Dives (day / night) | 5–30 m / 2–15 m; 35 min at depth, 1 min at the surface |
| Depth range (optimum) | 0–100 m (2–30) |
| Temperature (optimum) | 18–33 °C (24–30) |
| Nesting / hatching season (Jan–Dec) | 0 0 0 0 0.3 0.6 1 1 1 0.8 0.5 0.2 |
| Habitat | coral_reef:30|hard_bottom:10 |
| Human-caused mortality | Gillnet (0.5% per year, release mortality 50%) |
| Biomass | 0.0005 t/km² over the domain |

**Sources.** Order-of-magnitude biomass (flagged); growth to maturity ~75 cm SCL at ~20 y (Diez & van Dam 2002, Mona Island); sponge feeding on reefs modelled as grazing on coral reef / hard bottom; nesting May-Nov. Values marked as order-of-magnitude are placeholders for a stock assessment or survey estimate. See `examples/ProtectedSpecies/SOURCES.md` before research use; edit `examples/ProtectedSpecies/species_table.csv` and re-run `python3 examples/ProtectedSpecies/build_examples.py`.

## Food web

14 resource groups: the regional web, edited for this species (guild `hawksbill` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Sponges, Krill & Large Zooplankton |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Barracuda, Lionfish (invasive), Reef Sharks, Seabirds, Large Sharks, Dolphinfish & Tunas |
| Predators of early life stages only | Cephalopods |
| Competitors (groups holding the other stocks of its guild) | shared prey only |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Sponges (library); added Seabirds (library); added Large Sharks (library); added Dolphinfish & Tunas (library).

**Diet sources.** Hawksbill: sponges (Meylan 1988; Leon & Bjorndal 2002). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

Grid, habitat, base food web and ocean forcing are those of the SEDAR Caribbean examples (`examples/SEDAR/Caribbean/data`); forcing is downloaded on first run.

```bash
julia run_scenario.jl examples/ProtectedSpecies/Caribbean/HawksbillSeaTurtle
```
