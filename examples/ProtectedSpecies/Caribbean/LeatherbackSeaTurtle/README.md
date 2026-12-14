# Leatherback Sea Turtle (*Dermochelys coriacea*) — Eastern Caribbean (US Caribbean: Puerto Rico & USVI)

Stock: **Northwest Atlantic DPS (Puerto Rico & USVI nesting)**. Status: ESA endangered. Group: sea turtle.

| Input | Value |
|---|---|
| Maximum size / age | 1800 mm SCL / 45 y |
| Size at birth / hatching | 60 mm |
| Growth (VB) | L∞ 1550 mm, K 0.22 yr⁻¹, t₀ -0.18 |
| Length–weight | W(g) = 0.24 · L(cm)^2.86 |
| Maturity / M | 1350 mm / 0.1 yr⁻¹ |
| Energetics | MR_type 6: reptile resting metabolism R = 0.79 · W^0.83 · e^(0.04 T) (mg O2/day) |
| Feeding | preys on Gelatinous Zooplankton (prey/predator length 0.0005–0.15) |
| Dives (day / night) | 50–300 m / 10–60 m; 15 min at depth, 3 min at the surface |
| Depth range (optimum) | 0–6000 m (50–3000) |
| Temperature (optimum) | 5–32 °C (15–28) |
| Nesting / hatching season (Jan–Dec) | 0 0 0.5 1 1 1 0.5 0 0 0 0 0 |
| Habitat | none (pelagic) |
| Human-caused mortality | Gillnet (0.5% per year, release mortality 50%); PelagicLongline (0.2% per year, release mortality 30%) |
| Biomass | 0.0003 t/km² over the domain |

**Sources.** Order-of-magnitude biomass (flagged); nesting Mar-Jul (Culebra, Sandy Point St. Croix); growth Avens et al. 2009; jellyfish diet. Values marked as order-of-magnitude are placeholders for a stock assessment or survey estimate. See `examples/ProtectedSpecies/SOURCES.md` before research use; edit `examples/ProtectedSpecies/species_table.csv` and re-run `python3 examples/ProtectedSpecies/build_examples.py`.

## Food web

11 resource groups: the regional web, edited for this species (guild `leatherback` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Gelatinous Zooplankton |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Jacks & Barracuda, Reef Sharks |
| Predators of early life stages only | Cephalopods, Lionfish (invasive) |
| Competitors (groups holding the other stocks of its guild) | shared prey only |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: added Gelatinous Zooplankton (library).

**Diet sources.** Leatherback: scyphozoan jellyfish and salps (Heaslip et al. 2012). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

Grid, habitat, base food web and ocean forcing are those of the SEDAR Caribbean examples (`examples/SEDAR/Caribbean/data`); forcing is downloaded on first run.

```bash
julia run_scenario.jl examples/ProtectedSpecies/Caribbean/LeatherbackSeaTurtle
```
