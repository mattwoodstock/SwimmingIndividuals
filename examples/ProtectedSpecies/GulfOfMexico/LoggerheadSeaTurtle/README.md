# Loggerhead Sea Turtle (*Caretta caretta*) — Gulf of Mexico (Gulf of America)

Stock: **Northwest Atlantic Ocean DPS**. Status: ESA threatened. Group: sea turtle.

| Input | Value |
|---|---|
| Maximum size / age | 1100 mm SCL / 70 y |
| Size at birth / hatching | 45 mm |
| Growth (VB) | L∞ 950 mm, K 0.07 yr⁻¹, t₀ -0.69 |
| Length–weight | W(g) = 0.28 · L(cm)^2.86 |
| Maturity / M | 870 mm / 0.07 yr⁻¹ |
| Energetics | MR_type 6: reptile resting metabolism R = 0.394 · W^0.83 · e^(0.0916 T) (mg O2/day) |
| Feeding | preys on Benthic Crustaceans, Snails & Bivalves, Sea Urchins & Echinoderms, Gelatinous Zooplankton (prey/predator length 0.01–0.7) |
| Dives (day / night) | 5–80 m / 5–40 m; 25 min at depth, 2 min at the surface |
| Depth range (optimum) | 0–2000 m (10–100) |
| Temperature (optimum) | 10–33 °C (20–29) |
| Nesting / hatching season (Jan–Dec) | 0 0 0 0 0.5 1 1 0.5 0.1 0 0 0 |
| Habitat | hard_bottom:5|sand:2|coral_reef:3 |
| Human-caused mortality | ShrimpTrawl (1% per year, release mortality 30%); PelagicLongline (0.3% per year, release mortality 30%) |
| Biomass | 0.01 t/km² over the domain |

**Sources.** Order-of-magnitude biomass (~14,000 t, flagged; Ceriani et al. 2019 in-water abundance); growth to maturity ~87 cm SCL at ~35 y (Avens et al. 2015); nesting May-Aug; reptile resting metabolism. Values marked as order-of-magnitude are placeholders for a stock assessment or survey estimate. See `examples/ProtectedSpecies/SOURCES.md` before research use; edit `examples/ProtectedSpecies/species_table.csv` and re-run `python3 examples/ProtectedSpecies/build_examples.py`.

## Food web

16 resource groups: the regional web, edited for this species (guild `loggerhead` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Benthic Crustaceans, Snails & Bivalves, Sea Urchins & Echinoderms, Gelatinous Zooplankton |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Amberjack, Groupers, Coastal Sharks, Bottlenose Dolphin, Seabirds, Large Sharks, Dolphinfish & Tunas |
| Predators of early life stages only | Cephalopods |
| Competitors (groups holding the other stocks of its guild) | shared prey only |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Snails & Bivalves (library); added Sea Urchins & Echinoderms (library); added Seabirds (library); added Large Sharks (library); added Dolphinfish & Tunas (library).

**Diet sources.** Loggerhead: crabs, whelks, bivalves, sea pens and urchins (Plotkin et al. 1993; Seney & Musick 2007); hatchling and adult predators as for other hard-shelled turtles. Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

Grid, habitat, base food web and ocean forcing are those of the SEDAR GulfOfMexico examples (`examples/SEDAR/GulfOfMexico/data`); forcing is downloaded on first run.

```bash
julia run_scenario.jl examples/ProtectedSpecies/GulfOfMexico/LoggerheadSeaTurtle
```
