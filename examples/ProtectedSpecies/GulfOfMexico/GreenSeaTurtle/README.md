# Green Sea Turtle (*Chelonia mydas*) — Gulf of Mexico (Gulf of America)

Stock: **North Atlantic DPS**. Status: ESA threatened. Group: sea turtle.

| Input | Value |
|---|---|
| Maximum size / age | 1200 mm SCL / 70 y |
| Size at birth / hatching | 50 mm |
| Growth (VB) | L∞ 1050 mm, K 0.07 yr⁻¹, t₀ -0.7 |
| Length–weight | W(g) = 0.286 · L(cm)^2.86 |
| Maturity / M | 900 mm / 0.08 yr⁻¹ |
| Energetics | MR_type 6: reptile resting metabolism R = 0.394 · W^0.83 · e^(0.0916 T) (mg O2/day) |
| Feeding | preys on Krill & Large Zooplankton, Gelatinous Zooplankton (prey/predator length 0.02–0.5); grazes seagrass, coral_reef at up to 0.03 g/g/day (2400 J/g, egestion 0.5) |
| Dives (day / night) | 2–15 m / 2–10 m; 30 min at depth, 1 min at the surface |
| Depth range (optimum) | 0–100 m (1–20) |
| Temperature (optimum) | 10–33 °C (22–30) |
| Nesting / hatching season (Jan–Dec) | 0 0 0 0 0 0.6 1 1 0.6 0.1 0 0 |
| Habitat | seagrass:20|coral_reef:5|hard_bottom:3 |
| Human-caused mortality | Gillnet (0.3% per year, release mortality 50%); VesselStrike (0.2% per year, release mortality 50%) |
| Biomass | 0.002 t/km² over the domain |

**Sources.** Order-of-magnitude biomass (flagged); slow growth to maturity ~90 cm SCL at 25-35 y (Goshe et al. 2010); adults graze seagrass and algae (Graze_* traits, digestibility via Egestion 0.5); nesting Jun-Sep. Values marked as order-of-magnitude are placeholders for a stock assessment or survey estimate. See `examples/ProtectedSpecies/SOURCES.md` before research use; edit `examples/ProtectedSpecies/species_table.csv` and re-run `python3 examples/ProtectedSpecies/build_examples.py`.

## Food web

14 resource groups: the regional web, edited for this species (guild `green_turtle` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Krill & Large Zooplankton, Gelatinous Zooplankton |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Amberjack, Groupers, Coastal Sharks, Bottlenose Dolphin, Large Sharks, Dolphinfish & Tunas |
| Predators of early life stages only | Cephalopods, Seabirds |
| Competitors (groups holding the other stocks of its guild) | shared prey only |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Seabirds (library); added Large Sharks (library); added Dolphinfish & Tunas (library).

**Diet sources.** Green turtles graze seagrass and algae (Graze_Habitat; Bjorndal 1997); pelagic juveniles are omnivores. Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

Grid, habitat, base food web and ocean forcing are those of the SEDAR GulfOfMexico examples (`examples/SEDAR/GulfOfMexico/data`); forcing is downloaded on first run.

```bash
julia run_scenario.jl examples/ProtectedSpecies/GulfOfMexico/GreenSeaTurtle
```
