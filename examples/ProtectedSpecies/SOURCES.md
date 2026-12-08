# Protected species examples: sources and assumptions

These examples put marine mammals and sea turtles on the SEDAR regional grids
(`examples/SEDAR/<Region>/data`: grid, bathymetry, habitat, base food web, CEFI MOM6 forcing).
They exist to show how to model air-breathing, non-fish species. They are **not
assessments**. Several inputs are order-of-magnitude placeholders, and those inputs are flagged in
`species_table.csv` (`sources` column) and in each README.

## How the model represents them

| Process | Setting | Why |
|---|---|---|
| Behaviour | `Type = pelagic_diver`, with `Dive_*`, `Dive_Interval` (bottom time, min) and `Surface_Interval` (min) | They breathe air: they dive from the surface to a depth range and return |
| Currents | `Advection = 0`, `advection = 0` | Strong swimmers are not displaced by currents |
| Oxygen | `O2_Min = 0`, no `o2-bottom` preference | Hypoxic water does not limit them directly |
| Mammal energetics | `MR_type = 2`: field metabolic rate `FMR_coef · kg^0.75` kcal/day | Endotherms: cost does not follow water temperature |
| Turtle energetics | `MR_type = 6`: reptile resting metabolism, `Resp_b` 0.83 | Ectotherms with a lower mass exponent than fish |
| Offspring | `Repro_Mode = birth`, `Larval_Size` = size at birth or hatching, `Larval_Duration` = 1 day | One calf, or a clutch of large-yolked hatchlings, costs its full energy |
| Stomach | `Max_Stomach_a` 0.05 (mammals) / 0.03 (turtles), `Max_Stomach_b` 1 | Capacity in proportion to body mass. The fish default (0.1·W^0.75) caps a 180 kg dolphin at about 3.5 kg of fish a day, well below its roughly 9 kg requirement |
| Diet | `Diet` trait, set by the guild | e.g. leatherbacks eat only gelatinous zooplankton; sperm whales eat deep-water squid |
| Grazing | `Graze_*` traits (new) | Green turtles, hawksbills (sponges, as reef grazing) and manatees feed on bottom habitat |
| Human-caused mortality | Fleets with no retention (`SlotMin` above any size), `DiscardMort_a` = post-release mortality | Bycatch and vessel strikes. Daily encounter probability = annual rate / (365 · release mortality) |

Each example's food web is the regional web edited by the rules of the species' guild
(`guild` column; see `examples/SEDAR/FOOD_WEBS.md`):
- key prey groups are added and named in `Diet`;
- turtles gain seabird, pelagic-fish and large-shark predators, and dolphins gain large sharks;
- a group that is the species itself (Bottlenose Dolphin in the Gulf and South Atlantic webs) is removed, so it is not counted twice.

## Values and sources

**Abundance (biomass, t/km² over the domain)**

- Common bottlenose dolphin, Gulf
  - Source: NOAA Fisheries Stock Assessment Reports (northern Gulf continental shelf stock, about 63,000 animals; oceanic stock smaller).
  - Mean mass about 180 kg, giving about 11,000 t. Rounded to 0.008 t/km² over the 1.43 million km² Gulf domain.
- Common bottlenose dolphin, South Atlantic: the coastal and shelf stocks total about 20,000 animals, giving about 4,000 t.
- Sperm whale, Gulf: NOAA SAR (northern Gulf stock, about 1,200 whales). Mean mass 15 t.
- Rice's whale, Gulf: NOAA SAR, about 51 whales at about 12 t each.
- Florida manatee: USFWS statewide minimum count of about 8,800, about 55 % Gulf coast and 45 % Atlantic. Mean mass about 450 kg.
- Antillean manatee (Puerto Rico): about 700 animals.
- Sea turtles: **order of magnitude only**. In-water abundance of loggerheads on the US Atlantic and Gulf shelves comes from aerial surveys (Ceriani et al. 2019). Other turtles are scaled to nesting numbers. Replace these values with survey estimates before using them.

**Growth and life history**

| Species | Growth / maturity | Source |
|---|---|---|
| Bottlenose dolphin | L∞ 2550 mm, K 0.35; mature about 230 cm, 8–10 y; longevity 57 y | Sarasota Bay long-term study (Wells & Scott; Read et al. 1993) |
| Sperm whale | female-weighted L∞ 11 m, K 0.1; LW W(t) = 0.006648 L(m)^3.18 | Lockyer 1976, 1981 |
| Rice's whale | Bryde's-whale growth and LW W(t) = 0.0154 L(m)^2.84 | Rosel et al. 2021; Bryde's whale literature |
| Kemp's ridley | maturity about 60 cm SCL at about 12 y | Avens et al. 2017 |
| Loggerhead | maturity about 87 cm SCL at about 35 y | Avens et al. 2015 |
| Green turtle | maturity about 90 cm SCL at 25–35 y | Goshe et al. 2010 |
| Leatherback | maturity about 135 cm CCL at 9–15 y | Avens et al. 2009 |
| Hawksbill | maturity about 75 cm SCL at about 20 y | Diez & van Dam 2002 (Mona Island) |
| Manatee | L∞ 3.1 m; mature about 2.6 m at 3–5 y; longevity 60 y | USFWS, Marmontel 1995 |

Turtle length–weight relationships are fitted to hatchling and adult masses (e.g. Kemp's ridley: 17 g and 40 kg).

**Energetics**

- Mammals
  - `FMR_coef` 200 (bottlenose dolphin, about 3× Kleiber; field metabolic rates of captive and wild *Tursiops*).
  - 140 for large whales (about 2× Kleiber).
  - 60 for manatees, whose metabolic rate is about 25–35 % of Kleiber (Irvine 1983).
- Sea turtles
  - Resting metabolism is 0.3 ml O₂ kg⁻¹ min⁻¹ for a 50 kg turtle at 25 °C, with a mass exponent of 0.83 (green turtle). Q₁₀ is 2.5. This gives `Resp_a` 0.394, `Resp_b` 0.83 and `Resp_q` 0.0916 (mg O₂ day⁻¹, g, °C).
  - Leatherbacks are gigantotherms with an elevated metabolism that responds weakly to water temperature: `Resp_a` doubled, `Resp_q` 0.04.
- Grazing
  - Green turtles: seagrass and algae, up to 3 % of body mass per day at 2,400 J/g, with 50 % egested.
  - Manatees: seagrass, 4–10 % of body mass per day (9 % at full cover) at 1,500 J/g.
  - Hawksbills: sponges on reefs, 2 % per day at 1,500 J/g.

**Human-caused mortality**

These are annual rates, chosen to match the order of mortality and serious injury (M/SI) per stock in the NOAA SARs, or recovery-plan estimates for turtles:

- Shrimp trawl bycatch of Kemp's ridley and loggerhead turtles: about 1–2 % per year, with turtle excluder devices.
- Gillnets and pelagic longline: 0.1–0.5 % per year.
- Vessel strikes: about 1.1 % per year for Florida manatees (watercraft deaths about 100 per year).
- Rice's whale: about 1 % per year from vessel strikes. Any human-caused mortality above its potential biological removal of 0.1 whale per year is significant.

**Seasonality.** Calving and nesting rows give the relative timing of births and hatching:

- Dolphins calve in spring and summer.
- Sperm whales calve year-round, peaking in summer.
- Kemp's ridleys nest from April to July (arribadas at Rancho Nuevo, Tamaulipas).
- Loggerheads nest from May to August.
- Green turtles nest from June to September.
- Leatherbacks nest from March to July.
- Hawksbills nest from May to November.

**Not included.** North Atlantic right whales and humpback whales migrate between the South Atlantic calving grounds and northern feeding grounds outside the model domain. A closed-domain example would misrepresent their energetics, so they are not modelled here.

## Main references

- NOAA Fisheries, Marine Mammal Stock Assessment Reports (Atlantic and Gulf of Mexico), https://www.fisheries.noaa.gov/national/marine-mammal-protection/marine-mammal-stock-assessments
- Avens L. et al. (2009, 2015, 2017): skeletochronology growth of leatherback, loggerhead and Kemp's ridley turtles.
- Goshe L.R. et al. (2010) *Marine Biology* 157: green turtle growth.
- Ceriani S.A. et al. (2019) *Marine Biology*: loggerhead in-water abundance.
- Lockyer C. (1976, 1981): body weights and growth of large whales.
- Rosel P.E. et al. (2021) *Marine Mammal Science*: description of Rice's whale.
- Irvine A.B. (1983) *Biological Conservation*: manatee metabolism and cold stress.
- Wallace B.P. & Jones T.T. (2008) *J. Exp. Mar. Biol. Ecol.*: what makes marine turtles go: a review of metabolic rates.
