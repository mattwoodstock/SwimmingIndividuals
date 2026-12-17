---
title: "Examples and Example Data"
---

## Example scenarios

| Example | Focus |
|---|---|
| `examples/SEDAR/<Region>/<Stock>` | One example per SEDAR-assessed stock in the Gulf, the US South Atlantic and the US Caribbean (below) |
| `examples/ProtectedSpecies/<Region>/<Species>` | Marine mammals and sea turtles on the SEDAR regional grids (below) |
| `examples/Mackerel`, `examples/DVM`, `examples/Diver` | Manuscript examples: king mackerel fisheries; diel vertical migration; air-breathing divers (Gulf data in `examples/GulfOfMexicoData`) |

Run any of them from the repository root:

```bash
julia run_scenario.jl examples/SEDAR/GulfOfMexico/RedSnapper
```

## SEDAR stock examples

The Southeast Data, Assessment, and Review (SEDAR) process assesses the stocks of the Gulf, South Atlantic and Caribbean fishery management councils, the HMS sharks, and interstate stocks. `examples/SEDAR` holds one example per assessed stock and region:

| Region | Domain | Stocks |
|---|---|---|
| `GulfOfMexico` | 98.0–80.4° W, 23.5–30.9° N | 31: reef fish (snappers, groupers, tilefish, amberjack, triggerfish, hogfish), mutton and yellowtail snapper, black and goliath grouper, coastal pelagics (cobia, king and Spanish mackerel), Gulf menhaden, red drum, spiny lobster, 8 HMS sharks |
| `SouthAtlantic` | 81.6–74.5° W, 24.3–36.6° N | 32: reef fish (incl. black sea bass, snowy grouper, blueline and golden tilefish, red porgy, wreckfish), mutton and yellowtail snapper, black and goliath grouper, coastal pelagics, Atlantic menhaden, red drum, spiny lobster, 8 HMS sharks |
| `Caribbean` | 75.0–58.0° W, 10.0–22.0° N | 8: spiny lobster, queen conch, queen triggerfish, yellowtail snapper, stoplight parrotfish, red hind, mutton and silk snapper |

The Caribbean domain extends well beyond the US EEZ, from Hispaniola and the Mona Passage to the Lesser Antilles. This lets larvae from upstream sources reach Puerto Rico and the USVI. US fisheries are restricted to the US EEZ by a `fishery_closures` rule (`*,us_eez,only`).

**Stocks shared by the Gulf and South Atlantic councils.** Mutton snapper (SEDAR 79), yellowtail snapper (SEDAR 96), black grouper (SEDAR 19), goliath grouper (SEDAR 47) and spiny lobster are each assessed as one stock for both councils. Each has an example in `GulfOfMexico` and one in `SouthAtlantic`. The two use the same life history, and each region's `Biomass` is its share of the stock (`stock_share` in `species_table.csv`):

* mutton and yellowtail snapper use the jurisdictional ABC apportionment (18 % and 25 % Gulf);
* black grouper, goliath grouper and spiny lobster are split 50/50, because the assessments give no regional split.

Run both examples to model the whole stock. Hogfish (SEDAR 94) and scamp (SEDAR 68) are assessed in the same SEDAR, but as two stocks, so their regional examples have separate life histories.

**Design.**

* **One focal species per example.** Each stock is the only agent species. Its prey, competitors and predators are resource groups, so every example runs quickly and can be calibrated on its own.
* **Species-specific food webs.** Each example edits the regional base web by the rules of its guild (`examples/SEDAR/food_web_guilds.csv`):
    * its key prey become its `Diet`, adding groups the base web lacks (deep-water squid, slope fishes, molluscs, urchins, sponges) from `food_web_library.csv`;
    * specific predators are added (seabirds, pelagic fishes and large sharks);
    * the other assessed stocks it competes with become a competitor group, with their assessment biomass;
    * base groups that already contain the stock lose its biomass.

    Each README lists the prey, predators and competitors. `examples/SEDAR/FOOD_WEBS.md` describes the rules and sources.
* **Shared regional data.** All stocks in a region use the same grid, bathymetry, habitat, fishery zones, base food web and ocean forcing, in `examples/SEDAR/<Region>/data/`.
* **Habitat.**
    * *Gulf:* dbSEABED sediments and rock, UNEP-WCMC coral reefs, the FWC Unified Florida Reef Tract Map, and platforms and artificial reefs.
    * *South Atlantic:* usSEABED sediments and rock, UNEP-WCMC coral reefs, and the FWC map.
    * *Caribbean:* NOAA NCCOS habitat maps for Puerto Rico and the USVI, UNEP-WCMC coral reefs, and a bathymetry-based proxy (rugged shelf → hard bottom) where nothing is mapped.
* **Preferences by mode.** Pelagic species (mackerels, cobia, menhaden, sharks) have no habitat preference. Demersal species have juvenile and adult preferences.
* **Fisheries.** Each harvested stock has a commercial and a recreational fleet with a biomass-linked harvest rate (`QuotaMode = rate`) and the minimum size as the retention limit. Prohibited species (goliath grouper, dusky and sandbar sharks) have a bycatch fleet with release mortality only.
* **Calibration.** Each example has a `calibration/` folder with life-history targets (growth, maturity, natural mortality, maximum age) and switched-off placeholders for survey indices, landings and length compositions. `examples/SEDAR/make_synthetic_targets.jl` fills those placeholders with synthetic data from a run at known parameter values (a twin experiment), and `examples/SEDAR/slurm_template.sh` is the job template for `backend = slurm`.

::: {.callout-warning}
Growth, length–weight, maturity, natural mortality, maximum age and spawning season in `examples/SEDAR/species_table.csv` come from the cited SEDAR assessments, or from FishBase/SeaLifeBase regional records where an assessment does not report them. The `sources` column names the source of each stock's values, and `examples/SEDAR/SOURCES.md` lists the conversions. Depth, temperature, habitat, early-life and fishery values remain literature-based approximations; check them before research use. Edit the table, then regenerate every example with `python3 examples/SEDAR/build_examples.py`. Management areas are approximate coordinate boxes, and the Gulf platform and artificial-reef positions are synthetic (see `import_boem_platforms` for real BOEM data).
:::

`examples/SEDAR/STOCKS.md` lists every stock with its folder and assessment.

## Protected species examples

`examples/ProtectedSpecies` models marine mammals and sea turtles on the SEDAR regional grids and forcing, with food webs built by the same guild rules:

| Region | Species |
|---|---|
| `GulfOfMexico` | bottlenose dolphin, sperm whale, Rice's whale, Kemp's ridley, loggerhead and green turtles, Florida manatee |
| `SouthAtlantic` | bottlenose dolphin, loggerhead, green, Kemp's ridley and leatherback turtles, Florida manatee |
| `Caribbean` | hawksbill, green and leatherback turtles, Antillean manatee |

```bash
julia run_scenario.jl examples/ProtectedSpecies/GulfOfMexico/KempsRidleySeaTurtle
```

They show the non-fish options:

- **Diving air breathers.** `Type = pelagic_diver`, with no advection and no oxygen limit.
- **Taxon energetics.**
  - Mammals use a field metabolic rate (`MR_type` 2, `FMR_coef`).
  - Turtles use reptile respiration (`MR_type` 6).
  - Offspring are costed at birth or hatchling size (`Repro_Mode = birth`).
- **Diet restriction (`Diet`).**
  - Leatherbacks eat gelatinous zooplankton.
  - Sperm whales eat deep-water squid.
  - Rice's whales eat slope and mesopelagic fishes.
  - Hawksbills eat sponges.
- **Grazing on seagrass and reef habitat (`Graze_*`).** Green turtles, hawksbills and manatees.
- **Human-caused mortality.** Bycatch and vessel strikes are modelled as fleets with no retention and a post-release mortality.

Where the regional food web already contains the species as a resource group (bottlenose dolphin), the example drops that group from its web.

::: {.callout-warning}
These are demonstrations, not assessments. Mammal abundances follow NOAA stock assessment reports, but sea-turtle biomass is an order-of-magnitude placeholder. `examples/ProtectedSpecies/SOURCES.md` lists the sources and assumptions. Right and humpback whales migrate out of the domain and are not included. Regenerate with `python3 examples/ProtectedSpecies/build_examples.py` after editing `species_table.csv`.
:::

## Example data: one-year default and full download

The full multi-year ocean forcing is too large for the git repository (several hundred MB across the examples), so it is not stored on any branch. Instead, each region ships a **one-year default**: 12 monthly records of the NOAA CEFI regional MOM6-COBALT hindcast (Ross et al. 2023) in its data directory's `forcing_1yr/` folder. The model repeats that year for every simulated year, because dates outside a forcing file's range use the same calendar day of the nearest year in the file. Every example therefore runs straight after cloning, with no download. The default year (2014 for the SEDAR regions, 2019 for the Mackerel, DVM and Diver data) is a real year, so its anomalies repeat too.

For interannual variability, download the **full record** (2014–2023 for the SEDAR regions) with R:

```bash
Rscript tools/data_prep/get_example_data.R
```

or for one region, `Rscript tools/data_prep/get_example_data.R examples/SEDAR/Caribbean/data`. The script reads the region's `forcing_spec.csv`, looks in its `forcing/` folder, and downloads only the files that are not there yet, from the NOAA CEFI MOM6 hindcast on AWS Open Data. Only the area, years and depths the examples need are downloaded. It needs R with the packages `curl`, `jsonlite` and `ncdf4`, internet access and about 2 GB of memory. Each region takes a few minutes (the Caribbean about 8):

```r
install.packages(c("curl", "jsonlite", "ncdf4"))
```

The `forcing/` folder is ignored by git. When a file is there, the model uses it instead of the one-year default. At the start of a run, it says which one it is using.

Each region's data directory also carries a small `data_manifest.csv`, which tells the model how to download a missing file when neither copy exists:

```text
key,value
files,forcing/cefi_temp.nc;forcing/cefi_u.nc;...
fetch,Rscript tools/data_prep/get_example_data.R examples/SEDAR/GulfOfMexico/data
```

From Julia, `fetch_example_data("examples")` runs the same downloads.

| Region | Data directory | One-year default | Full record |
|---|---|---|---|
| Gulf of Mexico (SEDAR, protected species, showcase) | `examples/SEDAR/GulfOfMexico/data` | 15 MB (2014) | about 150 MB (2014–2023) |
| South Atlantic | `examples/SEDAR/SouthAtlantic/data` | 11 MB (2014) | about 110 MB (2014–2023) |
| Caribbean | `examples/SEDAR/Caribbean/data` | 33 MB (2014) | about 335 MB (2014–2023) |
| Mackerel, DVM, Diver | `examples/GulfOfMexicoData` | 15 MB (2019) | about 30 MB (surface 1993–2023; 3D 2019) |

| Environment variable | Effect |
|---|---|
| `SI_FULL_DATA=1` | Download and use the full record instead of the one-year default |
| `SI_AUTO_DATA=0` | Never download automatically; stop with an error instead |
| `SI_RSCRIPT=<exe>` | Rscript used for the download (default: `Rscript` on the PATH) |

Habitat rasters, bathymetry and fishery zones are small and stay in the repository. The scripts that build them from their sources are in each example's `data_prep/` folder and in `examples/SEDAR/data_prep/build_region.py`. `tools/data_prep/build_forcing.py` is a Python version of the forcing download, used by the regional builders.
