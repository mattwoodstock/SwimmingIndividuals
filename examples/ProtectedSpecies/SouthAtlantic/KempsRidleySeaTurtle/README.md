# Kemp's Ridley Sea Turtle (*Lepidochelys kempii*) — US South Atlantic

Stock: **Global (Gulf and NW Atlantic)**. Status: ESA endangered. Group: sea turtle.

| Input | Value |
|---|---|
| Maximum size / age | 750 mm SCL / 30 y |
| Size at birth / hatching | 44 mm |
| Growth (VB) | L∞ 680 mm, K 0.18 yr⁻¹, t₀ -0.37 |
| Length–weight | W(g) = 0.222 · L(cm)^2.9 |
| Maturity / M | 600 mm / 0.12 yr⁻¹ |
| Energetics | MR_type 6: reptile resting metabolism R = 0.394 · W^0.83 · e^(0.0916 T) (mg O2/day) |
| Feeding | preys on Benthic Crustaceans, Snails & Bivalves, Gelatinous Zooplankton (prey/predator length 0.01–0.7) |
| Dives (day / night) | 5–40 m / 5–30 m; 20 min at depth, 1 min at the surface |
| Depth range (optimum) | 0–200 m (2–50) |
| Temperature (optimum) | 10–33 °C (20–30) |
| Nesting / hatching season (Jan–Dec) | 0 0 0 0.5 1 1 0.5 0 0 0 0 0 |
| Habitat | mud:3|sand:2 |
| Human-caused mortality | ShrimpTrawl (2% per year, release mortality 30%) |
| Biomass | 0.0005 t/km² over the domain |

**Sources.** Juvenile foraging range in the South Atlantic; order-of-magnitude biomass (flagged); growth Avens et al. 2017. Values marked as order-of-magnitude are placeholders for a stock assessment or survey estimate. See `examples/ProtectedSpecies/SOURCES.md` before research use; edit `examples/ProtectedSpecies/species_table.csv` and re-run `python3 examples/ProtectedSpecies/build_examples.py`.

## Food web

15 resource groups: the regional web, edited for this species (guild `benthic_turtle` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Benthic Crustaceans, Snails & Bivalves, Gelatinous Zooplankton |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Amberjack, Groupers, Coastal Sharks, Bottlenose Dolphin, Seabirds, Large Sharks, Dolphinfish & Tunas |
| Predators of early life stages only | Cephalopods |
| Competitors (groups holding the other stocks of its guild) | shared prey only |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Snails & Bivalves (library); added Seabirds (library); added Large Sharks (library); added Dolphinfish & Tunas (library).

**Diet sources.** Kemp's ridley: crabs and molluscs on muddy shelves (Shaver 1991; Witzell & Schmid 2005); hatchlings are taken by seabirds and pelagic fishes, adults by tiger sharks. Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

Grid, habitat, base food web and ocean forcing are those of the SEDAR SouthAtlantic examples (`examples/SEDAR/SouthAtlantic/data`); forcing is downloaded on first run.

```bash
julia run_scenario.jl examples/ProtectedSpecies/SouthAtlantic/KempsRidleySeaTurtle
```
