# Species-specific food webs

Every SEDAR, protected-species and showcase example builds its own food web (resource
groups) from three tables. Edit them and re-run the builders:

```bash
python3 examples/SEDAR/build_examples.py
python3 examples/ProtectedSpecies/build_examples.py
python3 examples/Showcase/build_showcase.py
```

| File | What it holds |
|---|---|
| `<Region>/data/resource_traits.csv` and companions | The regional **base web**: plankton, forage fish, crustaceans, cephalopods and generic predators (jacks, groupers, sharks, dolphins) |
| `food_web_library.csv` | **Library groups** a species can add: traits, day/night depth, environmental and habitat preferences, sources |
| `food_web_guilds.csv` | **Guild rules**: diet, groups to add or remove, base groups that already contain the stock, competitor set, diet sources |
| `species_table.csv` (`guild` column; also in `examples/ProtectedSpecies`) | The guild of each stock or species |

`food_web.py` applies the rules. Each example folder gets its own `resource_traits.csv`,
`z_pool_distributions_day.csv`, `z_pool_distributions_night.csv` and
`growth_seasonality.csv`, and its README lists its prey, predators and competitors.

## The rules

1. **Key prey (`diet`).** These groups become the species' `Diet` trait, so it eats only
   them and only within its prey-size window. For example, triggerfish eat urchins,
   molluscs and crabs, but not forage fish. Names missing from a region are dropped (the
   Caribbean base web calls the clupeid group "Clupeids & Sardines").
2. **Added groups (`add`).** Library groups the base web lacks: deep-water squid for sperm
   whales, slope fishes for tilefishes, deep groupers and Rice's whales, molluscs and
   urchins for invertivores and loggerheads, sponges for hawksbills. Specific predators
   are added the same way: seabirds, pelagic fishes and large sharks for turtles, large
   sharks for dolphins and coastal sharks.
3. **Removed groups (`remove`).** A base group that is the species itself, such as
   Bottlenose Dolphin in a dolphin example.
4. **Overlapping groups (`overlaps`).** Base groups that already contain the stock (Groupers
   for gag, Coastal Sharks for blacktip, Clupeids for menhaden). The stock's own biomass
   is taken out of the group, which keeps at least a quarter of its base biomass.
5. **Competitors (`competitor_set`).** The other assessed stocks of the same set in the
   region become one resource group, for example vermilion, gray, lane, mutton and
   yellowtail snapper for Gulf red snapper. Its biomass is the sum of their `biomass`
   values in `species_table.csv`, which come from their assessments. Its sizes, depths,
   temperature and depth preferences and habitat come from their rows. Its mortality `Z`
   is their biomass-weighted natural mortality. The sets are: Reef Snappers & Sea Basses,
   Deep-water Groupers & Tilefishes, Reef Invertivores (triggerfish, porgies, hogfish)
   and Mackerels & Cobia. A guild can also add a set as predators, for example Reef
   Invertivores for spiny lobster and queen conch.

In the multispecies showcases (`examples/Showcase`), one web serves all the modelled
species. Competitor groups leave out every modelled stock. Base groups lose the biomass
of every modelled stock they contain. Each `Diet` also names the modelled species that
belong to its prey groups: menhaden for a clupeid eater, lobster for a crab eater, and
juvenile reef fish for a forage-fish eater.

Resource groups eat by prey size alone, with no diet of their own. The README's
predator list therefore shows every group whose prey-size window covers some of the
species' lengths. Depth, temperature and habitat decide where the two actually meet.

## Library groups

| Group | Regions | Role | Main users |
|---|---|---|---|
| Deep-water Squids | all | prey | sperm whale, Rice's whale, deep groupers, silk snapper |
| Mesopelagic Fishes | all | prey | Rice's whale |
| Deep Demersal Fishes | all | prey | tilefishes, deep groupers, wreckfish, silk snapper, Rice's whale |
| Offshore Small Pelagics | all | prey | mackerels, cobia, jacks, coastal sharks, vermilion snapper |
| Snails & Bivalves | all | prey | spiny lobster, hogfish, triggerfish, porgy, red grouper, goliath grouper, black sea bass, drum, smoothhounds, turtles |
| Sea Urchins & Echinoderms | all | prey | triggerfish, hogfish, porgy, tilefishes, spiny lobster, loggerhead |
| Sponges | Caribbean | prey | hawksbill |
| Gelatinous Zooplankton | Caribbean (already in the Gulf and South Atlantic webs) | prey | leatherback |
| Seabirds | all | predator | sea turtle hatchlings, menhaden |
| Large Sharks | all | predator | turtles, dolphins, coastal sharks, mackerels, cobia, manatee calves |
| Dolphinfish & Tunas | all | predator/competitor | turtle hatchlings, mackerels, cobia |

The `sources` column of `food_web_library.csv` gives the basis of each group. Sizes,
depth ranges and energy densities follow the cited biology. **Biomasses, growth rates
and mortalities are order-of-magnitude values** set to be consistent with the regional
base web and with published Ecopath models of the Gulf of Mexico (Walters et al. 2008;
Geers et al. 2016), the South Atlantic Bight (Okey & Pugliese 2001) and Caribbean reefs
(Opitz 1996). They have not been taken line by line from those models.

::: {.callout-warning}
The diet references in `food_web_guilds.csv` and the library sources were compiled from
the literature without checking each one against the original publication. Check them,
and the library biomasses, before research use. For a calibrated application, replace
the library values with those of the regional Ecopath model.
:::

## Effect on results

The rework changes results for every SEDAR and protected-species example. Each species
now eats only its key prey, and several gain prey that were missing (deep squid, slope
fishes, molluscs, urchins, sponges). Species with specific predators added (turtles,
coastal sharks, mackerels) face more predation. Competitor groups reduce the food
available to stocks with assessed competitors.

The manuscript examples (`examples/Mackerel`, `examples/DVM`, `examples/Diver`) are unchanged.
