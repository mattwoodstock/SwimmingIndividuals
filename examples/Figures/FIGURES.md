# SwimmingIndividuals figures

The R scripts in this folder build manuscript-ready figures (vector PDF and
300 dpi PNG, 180 mm wide, Okabe–Ito colours) in `images/figures/`.

```bash
Rscript examples/Figures/make_figures.R                     # every figure
```

```bash
Rscript examples/Figures/make_figures.R theory methods setup  # figures that need no model run
```

| Group | Script | Figures | Needs |
|---|---|---|---|
| theory | `R/fig_theory.R` | 1, 2 | `examples/*/species_table.csv` |
| methods | `R/fig_methods.R` | 3 | nothing |
| setup | `R/fig_setup.R` | 4, 5, 6 | regional data in `examples/SEDAR/<Region>/data` |
| results | `R/fig_results.R` | 7, 8, 9 | showcase runs (below) |
| capacities | `R/fig_capacities.R` | 10 | showcase runs (below) |

Shared helpers (theme, palettes, readers for every model output, `save_fig()`,
`cite()`) are in `R/common.R`. Use them for your own figures: each reader takes
a `showcase()` object, or you can point `sc$dir` at any results folder.

**Showcase runs.** Figures 7–10 use three multispecies scenarios built by
`examples/Showcase/build_showcase.py`. Each combines SEDAR stocks and protected
species and runs for 60 days with 12-hour steps:

```bash
julia --project -t auto run_scenario.jl examples/Showcase/GulfOfMexico
```

```bash
julia --project -t auto run_scenario.jl examples/Showcase/SouthAtlantic
```

```bash
julia --project -t auto run_scenario.jl examples/Showcase/Caribbean
```

Outputs are written to `examples/Showcase/<Region>/results`. Set `SI_RESULTS`
to read them from another folder (one sub-folder per region). These short runs
show what the model produces. They are not calibrated projections.

On a CPU the showcases need about 8 GB (South Atlantic, Gulf of Mexico) to
12 GB (Caribbean) of memory, so run them one at a time on a 16 GB machine.

**R packages:** ggplot2 (≥ 3.4), patchwork, data.table, ncdf4, scales, sf,
rnaturalearthdata, hdf5r and ragg.

## Figure legends

**Figure 1. Bioenergetic theory by taxon.**
- (a) Mass-specific routine metabolism at 25 °C for each taxon's respiration model: fish, crustacean (molting), mollusc, sea turtle (leatherback shown separately) and marine mammal (field metabolic rate, FMR).
- (b) Thermal sensitivity of metabolism relative to 20 °C.
- (c) Assimilation: the fractions of consumption lost to egestion, excretion and specific dynamic action (SDA).
- (d) Allocation between growth and reproduction around maturity. Indeterminate growth is shown for Gulf red snapper and determinate growth for queen conch.
- (e) Molt-step growth of spiny lobster compared with its von Bertalanffy curve.
- (f) Holling type II functional response.

**Figure 2. Process formulations.**
- (a) Prey-size windows by species and taxon.
- (b) Reynolds-number weighting of passive drift by body length and temperature.
- (c) Dive cycles of protected species: bottom time and surface recovery.
- (d) Logistic fishery selectivity.
- (e) Depth-dependent release mortality.
- (f) Temperature-dependent gut evacuation.
- (g) Graded starvation: the share of a school that dies as reserves are exhausted.

**Figure 3. Model schedule.** The order of processes in one time step (`src/timestep.jl`), grouped into environment, movement, agents, food web and output. The diagram also shows the input files that drive each stage, the source files that implement it, and the outputs written.

**Figure 4. Model domains.** For the Gulf of Mexico, US South Atlantic and US Caribbean domains:
- bathymetry, with 50, 200 and 1000 m contours;
- dominant benthic habitat per 0.1° cell (cover ≥ 10%);
- spatial management zones.

**Figure 5. Ocean forcing.** Climatologies for 2014–2023 from the CEFI MOM6-COBALT NWA12 hindcast after regridding to the model grid:
- surface temperature in winter (January–March) and summer (July–September);
- bottom temperature in summer;
- bottom dissolved oxygen in summer.

**Figure 6. Life-history inputs.** For all SEDAR stocks and protected species:
- (a) von Bertalanffy growth curves;
- (b) K against L∞;
- (c) Beverton–Holt invariants: M/K against L50/L∞, with the typical teleost range shaded;
- (d) initial biomass by region and taxon.

**Figures 7–9. Regional results** (Gulf of Mexico, US South Atlantic, US Caribbean):
- (a) biomass of each agent species relative to its starting value;
- (b) map of agent biomass at the last output;
- (c) biomass-weighted depth distributions;
- (d) length composition at the start (dotted) and end (solid);
- (e) post-larval deaths by cause, from the mortality budget;
- (f) diet composition: modelled agents, and resource groups that make up at least 5% of any diet;
- (g) cumulative landings, bycatch and dead discards by fleet.

**Figure 10. Model capacities across regions.**
- (a) Emergent food webs. Each agent species is placed at the trophic level computed from its simulated diet. Edges show diet links of at least 2%, with width proportional to the share.
- (b) Emergent length-at-age compared with the von Bertalanffy input (dashed), for one species per taxon.
- (c) Reynolds number of each agent against length. The shaded region is where drift is at least half passive.
- (d) Protected species: annualised deaths from fisheries interactions compared with natural causes.
- (e) Habitat selection: log₂ of the ratio of biomass share to area share for each habitat type.

## References

- Andersen KH (2019) *Fish Ecology, Evolution, and Exploitation: A New Theoretical Synthesis*. Princeton University Press.
- Avens L, Taylor JC, Goshe LR, Jones TT, Hastings M (2009) Use of skeletochronological analysis to estimate the age of leatherback sea turtles *Dermochelys coriacea* in the western North Atlantic. *Endangered Species Research* 8:165–177.
- Avens L, Goshe LR, Coggins L, Snover ML, Pajuelo M, Bjorndal KA, Bolten AB (2015) Age and size at maturation- and adult-stage duration for loggerhead sea turtles in the western North Atlantic. *Marine Biology* 162:1749–1767.
- Avens L, Goshe LR, Coggins L, Shaver DJ, Higgins B, Landry AM, Bailey R (2017) Variability in age and size at maturation, reproductive longevity, and long-term growth dynamics for Kemp's ridley sea turtles in the Gulf of Mexico. *PLoS ONE* 12:e0173999.
- Beverton RJH, Holt SJ (1959) A review of the lifespans and mortality rates of fish in nature, and their relation to growth and other physiological characteristics. *CIBA Foundation Colloquia on Ageing* 5:142–180.
- Buczkowski BJ, Reid JA, Jenkins CJ, Reid JM, Williams SJ, Flocks JG (2006) usSEABED: Gulf of Mexico and Caribbean (Puerto Rico and U.S. Virgin Islands) offshore surficial sediment data release. *U.S. Geological Survey Data Series* 146.
- Charnov EL (1993) *Life History Invariants*. Oxford University Press.
- Clarke A, Johnston NM (1999) Scaling of metabolic rate with body mass and temperature in teleost fish. *Journal of Animal Ecology* 68:893–905.
- Crear BJ, Forteath GNR (2000/2001) Oxygen consumption of rock lobsters in relation to body mass and temperature. *(The title, journal and year still need checking: the model uses a* Panulirus cygnus *mass–temperature relationship attributed to these authors.)*
- Elliott JM, Persson L (1978) The estimation of daily rates of food consumption for fish. *Journal of Animal Ecology* 47:977–991.
- FWC (Florida Fish and Wildlife Conservation Commission) (2010) Stock assessment of spiny lobster, *Panulirus argus*, in the Southeast United States. SEDAR 8 Update Assessment.
- FWC Fish and Wildlife Research Institute. Unified Florida Reef Tract Map, version 2.2.
- Froese R, Pauly D (eds) (2024) FishBase. www.fishbase.org.
- Fuiman LA, Batty RS (1997) What a drag it is getting cold: partitioning the physical and physiological effects of temperature on fish swimming. *Journal of Experimental Biology* 200:1745–1755.
- Fuiman LA, Webb PW (1988) Ontogeny of routine swimming activity and performance in zebra danios (Teleostei: Cyprinidae). *Animal Behaviour* 36:250–261.
- Goshe LR, Avens L, Scharf FS, Southwood AL (2010) Estimation of age at maturation and growth of Atlantic green turtles (*Chelonia mydas*) using skeletochronology. *Marine Biology* 157:1725–1740.
- Grimm V, Railsback SF, Vincenot CE, et al. (2020) The ODD protocol for describing agent-based and other simulation models: a second update to improve clarity, replication, and structural realism. *Journal of Artificial Societies and Social Simulation* 23(2):7.
- Hanson PC, Johnson TB, Schindler DE, Kitchell JF (1997) *Fish Bioenergetics 3.0*. University of Wisconsin Sea Grant Institute, WISCU-T-97-001.
- Hartnoll RG (1982) Growth. In: Bliss DE (ed) *The Biology of Crustacea*, Vol. 2. Academic Press, pp 111–196.
- Holling CS (1959) Some characteristics of simple types of predation and parasitism. *Canadian Entomologist* 91:385–398.
- Irvine AB (1983) Manatee metabolism and its influence on distribution in Florida. *Biological Conservation* 25:315–334.
- Jenkins CJ (1997) Building offshore soils databases. *Sea Technology* 38(12):25–28.
- Kendall MS, Kruer CR, Buja KR, et al. (2001) *Methods used to map the benthic habitats of Puerto Rico and the U.S. Virgin Islands*. NOAA Technical Memorandum NOS NCCOS CCMA 152.
- Kitchell JF, Stewart DJ, Weininger D (1977) Applications of a bioenergetics model to yellow perch (*Perca flavescens*) and walleye (*Stizostedion vitreum vitreum*). *Journal of the Fisheries Research Board of Canada* 34:1922–1935.
- Kleiber M (1947) Body size and metabolic rate. *Physiological Reviews* 27:511–541.
- Manly BFJ, McDonald LL, Thomas DL, McDonald TL, Erickson WP (2002) *Resource Selection by Animals*, 2nd ed. Kluwer.
- Natural Earth. Free vector and raster map data. naturalearthdata.com.
- NOAA marine mammal stock assessment reports (SARs), Atlantic and Gulf of Mexico.
- NOAA NCEI (2022) ETOPO 2022 15 Arc-Second Global Relief Model. doi:10.25921/fd45-gt74.
- Odum WE, Heald EJ (1975) The detritus-based food web of an estuarine mangrove community. In: Cronin LE (ed) *Estuarine Research*, Vol. 1. Academic Press, pp 265–286.
- Palomares MLD, Pauly D (eds) (2024) SeaLifeBase. www.sealifebase.org.
- Pauly D, Christensen V, Dalsgaard J, Froese R, Torres F (1998) Fishing down marine food webs. *Science* 279:860–863.
- Reid JA, Reid JM, Jenkins CJ, et al. (2005) usSEABED: Atlantic coast offshore surficial sediment data release. *U.S. Geological Survey Data Series* 118.
- Ross AC, Stock CA, Adcroft A, et al. (2023) A high-resolution physical–biogeochemical model for marine resource applications in the northwest Atlantic (MOM6-COBALT-NWA12 v1.0). *Geoscientific Model Development* 16:6943–6985. doi:10.5194/gmd-16-6943-2023 (data: doi:10.5281/zenodo.7893386).
- Rummer JL, Bennett WA (2005) Physiological effects of swim bladder overexpansion and catastrophic decompression on red snapper. *Transactions of the American Fisheries Society* 134:1457–1470.
- Scheffer M, Baveco JM, DeAngelis DL, Rose KA, van Nes EH (1995) Super-individuals: a simple solution for modelling large populations on an individual basis. *Ecological Modelling* 80:161–170.
- SEDAR 14 (2007) Caribbean Queen Conch. SEDAR, North Charleston SC.
- SEDAR 74 (2023) Gulf of Mexico Red Snapper. SEDAR, North Charleston SC.
- UNEP-WCMC, WorldFish Centre, WRI, TNC (2021) Global distribution of warm-water coral reefs, version 4.1. UN Environment Programme World Conservation Monitoring Centre.
- von Bertalanffy L (1938) A quantitative theory of organic growth. *Human Biology* 10:181–213.
- Wallace BP, Jones TT (2008) What makes marine turtles go: a review of metabolic rates and their consequences. *Journal of Experimental Marine Biology and Ecology* 356:8–24.
- Watwood SL, Miller PJO, Johnson M, Madsen PT, Tyack PL (2006) Deep-diving foraging behaviour of sperm whales (*Physeter macrocephalus*). *Journal of Animal Ecology* 75:814–825.
- Webb PW, Weihs D (1986) Functional locomotor morphology of early life history stages of fishes. *Transactions of the American Fisheries Society* 115:115–127.

The per-species sources for every stock are listed in `examples/SEDAR/SOURCES.md` and `examples/ProtectedSpecies/SOURCES.md`. Check bibliographic details against the original publications before submission.
