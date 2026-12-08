# Gulf Menhaden (*Brevoortia patronus*) — Gulf of Mexico (Gulf of America)

Stock assessment: **SEDAR 97 (2024)** (interstate / council). Group: interstate.

| Input | Value |
|---|---|
| Maximum size / age | 300 mm FL / 6 y |
| Growth (VB) | L∞ 230 mm, K 0.50 yr⁻¹, t₀ -0.7 |
| Length–weight | W(g) = 0.0119 · L(cm)^3.2 |
| Maturity L50 / M | 150 mm / 1.1 yr⁻¹ |
| Depth (optimum) | 0–60 m (2–20) |
| Temperature (optimum; `temp-surf`) | 10–34 °C (16–30) |
| Spawning (Jan–Dec) | 1 1 1 0.3 0 0 0 0 0 0.3 0.8 1 |
| Early life | 2.0 mm, 45 d, drift depth 5 m |
| Habitat (juvenile < 0 mm) | none |
| Habitat (adult) | none (pelagic: no habitat preference) |
| Fisheries | commercial + recreational, harvest rate F = 0.50 yr⁻¹, minimum size 0 mm |

**Sources.** SEDAR 97: M (ages 1-2), maturity at age 1; Linf set to match weight at age 4 (196 g); LW FishBase (Gulf, n=16495). Depth, temperature, habitat, early-life, movement and fishery values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against SEDAR 97 (2024) before research use (edit `examples/SEDAR/species_table.csv` and re-run `python3 examples/SEDAR/build_examples.py`).

## Food web

12 resource groups: the regional web, edited for this species (guild `menhaden` in `examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).

| Role | Groups |
|---|---|
| Prey (`Diet`) | Copepods & Small Zoop., Krill & Large Zooplankton |
| Predators of juveniles and adults (prey-size window reaches a fifth of the maximum length) | Cephalopods, Jacks & Amberjack, Groupers, Coastal Sharks, Bottlenose Dolphin, Seabirds |
| Predators of early life stages only | Clupeids (Menhaden-Sardine), Demersal Forage Fishes |
| Competitors (groups holding the other stocks of its guild) | Clupeids (Menhaden-Sardine) |

Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.

Changes to the regional web: Clupeids (Menhaden-Sardine): biomass 15 → 13 t/km² (the modelled gulf menhaden taken out); added Seabirds (library).

**Diet sources.** Menhaden filter phytoplankton and zooplankton (Friedland et al. 2006); eaten by seabirds, sharks, mackerels and drums (Vaughan et al. 2007). Library group values are order-of-magnitude estimates (see `examples/SEDAR/FOOD_WEBS.md`).

The environment, habitat and fishery zones are shared by every GulfOfMexico stock (`../data/`); the base food web is there too. Ocean forcing (NOAA CEFI MOM6, 2014–2023) is downloaded automatically on first run.

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/GulfMenhaden
```
