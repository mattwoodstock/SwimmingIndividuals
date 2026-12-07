# Sources of the life-history values in `species_table.csv`

Values were updated in December 2026 from the SEDAR assessment documents
(sedarweb.org) and the FishBase / SeaLifeBase tables (release 25.04). The
`sources` column of `species_table.csv` records, per stock, which values came
from which document; the generated README of every stock repeats it.

## What comes from where

| Columns | Source |
|---|---|
| `linf`, `k`, `t0`, `lwr_a`, `lwr_b`, `lmat`, `m`, `max_age`, `spawn` | The cited SEDAR assessment (SAR, data-workshop or update report) where it reports them |
| Length–weight where the assessment gives none | FishBase/SeaLifeBase `poplw`: the regional (US Gulf, South Atlantic or Caribbean) record with the largest sample, matched to the table's length type |
| Growth, maturity or LW for stocks without SEDAR studies (almaco jack, wreckfish, queen conch, Gulf Spanish mackerel growth, goliath grouper growth) | FishBase/SeaLifeBase regional records |
| `m` where the assessment gives only a maximum age | Hamel & Cope (2022): M = 5.4 / tmax (the method SEDAR 84 used); red hind uses the Hewitt & Hoenig (2005) values of SEDAR 35 |
| Depth, temperature, oxygen, habitat, early life (`larval_size`, `pld`, `larval_depth`), schooling, swimming speed, prey sizes, movement, fishery `f_target` and `size_limit` | Literature-based approximations (not updated from the assessments) |

## Conversions

* Lengths are in mm. `basis` is the length type that every length of the stock uses
  (`max_size`, `linf`, `lmat`, `juv_len`, `size_limit`, and the pup size of sharks).
  Where the assessment uses a different length type than the old table did, the stock's
  basis was switched to the assessment's, and the other lengths were converted with the
  fork/total length ratios below.
* Length–weight is W(g) = a · L(cm)^b. Assessment equations were converted:
  kg and mm: a·1000·10^b; kg and cm: a·1000; g and mm: a·10^b.
  Where the LW length type differs from the growth length type, a was rescaled by ratio^b.
  Gulf red grouper (SEDAR 88, gutted weight on FL with FL = 5.71 + 0.95 TL) was refitted to TL.
* L50 given as an age at 50 % maturity (A50) was converted with the stock's growth curve.
* Where several growth curves are reported, the female curve (sharks, king mackerel,
  sex-changing groupers use the combined curve) or the central/base-case curve was used.
  King mackerel (Gulf) t0 is not reported in SEDAR 38 and is set to -1.

| Stock | FL / TL | Stock | FL / TL |
|---|---|---|---|
| Red snapper | 0.91 | Blacktip shark | 0.80 |
| Vermilion snapper | 0.88 | Sandbar shark | 0.81 |
| Gray snapper | 0.94 | Dusky shark | 0.82 |
| Gag | 0.96 | Blacknose shark | 0.83 |
| Scamp | 0.95 | Atlantic sharpnose shark | 0.82 |
| Golden tilefish | 0.90 | Bonnethead | 0.83 |
| Blueline tilefish | 0.92 | Smoothhound / smooth dogfish | 0.82 |
| Red drum | 0.92 | Scalloped hammerhead | 0.74 |
| Silk snapper | 0.88 | | |

## Assessment citations corrected

Gulf menhaden SEDAR 97 (2024); Gulf and Atlantic scamp SEDAR 68OA (2022); Gulf gray
triggerfish SEDAR 43 (2015; SEDAR 62 was not completed); hogfish SEDAR 94 (2025, both
stocks); Gulf cobia SEDAR 28 and 2019 update; bonnethead SEDAR 34 (2013); Atlantic
golden tilefish SEDAR 89 (2024); blueline tilefish SEDAR 92 (2025); Atlantic gray
triggerfish SEDAR 82 (2024); Atlantic yellowtail snapper SEDAR 96 (2025); southern
Atlantic red drum SEDAR 93 (2024); Caribbean spiny lobster SEDAR 91 (2025); Caribbean
queen conch and mutton snapper SEDAR 14 (2007); Caribbean yellowtail snapper and
stoplight parrotfish SEDAR 84 (2025); queen triggerfish SEDAR 80 (2022); Gulf Spanish
mackerel SEDAR 81 (2023); Atlantic spiny lobster FWC SEDAR 8 update (2010); wreckfish is
not assessed through SEDAR.

## Review against the SEDAR reports (December 2026)

Every stock's growth, length-weight, maturity, natural mortality and maximum age were
checked against the final stock assessment report of its SEDAR (sedarweb.org: data
workshop and assessment sections, including the Stock Synthesis and BAM input tables).
Values that disagreed were corrected:

| Stock | Correction | Source |
|---|---|---|
| Mutton snapper (SE US) | Length type FL -> TL (the SEDAR 79 growth curve is in TL); max size 926 mm TL; LW a = 0.00663, b = 3.16 (TLmax); L50 403 -> 422 mm TL; M 0.11 -> 0.129 (longevity, tmax 42); spawning core Apr-Jul | SEDAR 79 DW report, Tables 2.13.1 and 2.13.7 |
| Gulf vermilion snapper | L50 160 -> 141 mm FL | SEDAR 67 Table 2 |
| Gulf gag | LW (whole weight) a = 0.00875, b = 3.08 | SEDAR 72 SS parameters |
| Gulf scamp | L50 314 -> 350 mm FL (A50 3.41 y; 363.7 mm TL) | SEDAR 68 |
| Gulf yellowedge grouper | LW a 0.02106 -> 0.0171 | SEDAR 85 SS parameters |
| Gulf gray triggerfish | LW FishBase -> a = 0.0216, b = 3.007 | SEDAR 43 SS parameters |
| Gulf cobia | LW FishBase -> a = 0.00964, b = 3.03 | SEDAR 28 SS parameters |
| Gulf king mackerel | Growth -> female SS estimates L∞ 1123 mm FL, K 0.361, t0 -0.07 (from L = 21 cm at age 0.5) | SEDAR 38 Gulf SAR, SS parameter table |
| King mackerel (both) | L50 650 -> 581 mm FL | SEDAR 38 SS parameters (Mat50% 58.1 cm) |
| Atlantic scamp | L50 330 -> 395 mm TL (female L50 375 mm FL); LW a = 0.0121, b = 3.00 (TLmax) | SEDAR 68 Atlantic SAR |
| Black grouper | L50 820 -> 856 mm TL | SEDAR 19 |
| Atlantic golden tilefish | LW from SEDAR 22 -> a = 0.00572, b = 3.159 | SEDAR 89 |
| Atlantic red grouper | L50 400 -> 443 mm TL (A50 2.8 y) | SEDAR 53 |
| Snowy grouper | L50 550 -> 585 mm TL (A50 5.6 y) | SEDAR 36 |

Minimum sizes are now on each stock's length type. The regulations are in inches TL,
and FL stocks are converted with the assessment's length-length equation:

* Gulf red snapper, 16 in TL: 378 mm FL;
* Gulf vermilion snapper, 10 in TL: 245 mm FL;
* lane snapper, 8 in TL: 183 mm FL;
* yellowtail snapper, 12 in TL: 248 mm FL.

Two other minimum sizes were wrong:

* Atlantic vermilion snapper is 12 in TL (305 mm; it was 347 mm);
* Atlantic red snapper has no minimum size (it was 558 mm).

Values that matched their reports were left unchanged. Atlantic greater amberjack keeps
L50 = 730 mm FL (Harris et al. 2007), although SEDAR 59 models age at 50 % maturity as
about 1 year.

`School_Size` is the largest number of individuals one agent (super-individual) holds.
It was raised where an example would start with more than about 200,000 agents, which
makes a run impractically slow. Examples include spiny lobster (10 -> 500, or 1000 in the
Caribbean), queen conch (100 -> 10,000), queen triggerfish, hogfish, red grouper,
Atlantic sharpnose shark and the mackerels. Results then use fewer, larger super-individuals. It
does not change the population that is modelled.

## Stocks assessed for both the Gulf and South Atlantic councils

Mutton snapper (SEDAR 79), yellowtail snapper (SEDAR 96), black grouper (SEDAR 19),
goliath grouper (SEDAR 47) and spiny lobster (joint Gulf and South Atlantic FMP) are each
one stock managed by both councils. Each has an example in both regions, with identical
life history. `stock_share` is the fraction of the stock in that region's example:

* Mutton snapper: 0.82 South Atlantic / 0.18 Gulf, the jurisdictional ABC
  apportionment given in SEDAR 79.
* Yellowtail snapper: 0.75 / 0.25, the apportionment given in SEDAR 96.
* Black grouper, goliath grouper and spiny lobster: 0.5 / 0.5. The assessments give no
  regional split, so replace this with your own estimate.

`Biomass` (t/km² over the domain) of each part = share × stock biomass / domain area. The
stock biomass is taken from the region that already had the example. `joint_with` names
the sister example.

The Atlantic & Gulf HMS shark stocks (sandbar, dusky, scalloped hammerhead) already had
examples in both regions. Their `Biomass` densities were set per region.

## Caveats

* Natural mortality is a single constant; most assessments use age-varying (Lorenzen) M
  scaled to the value given here.
* Gulf menhaden M (1.1) is the value for ages 1–2 of SEDAR 97; L∞ was set so that the
  weight at age 4 matches the assessment (196 g).
* Queen conch M (0.3) lies between the SEDAR 14 juvenile (0.52) and adult (0.1) values.
* Check values against the newest assessment before research use: SEDAR assessments are
  revised every few years.
