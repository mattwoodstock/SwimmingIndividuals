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

## Caveats

* Natural mortality is a single constant; most assessments use age-varying (Lorenzen) M
  scaled to the value given here.
* Gulf menhaden M (1.1) is the value for ages 1–2 of SEDAR 97; L∞ was set so that the
  weight at age 4 matches the assessment (196 g).
* Queen conch M (0.3) lies between the SEDAR 14 juvenile (0.52) and adult (0.1) values.
* Check values against the newest assessment before research use: SEDAR assessments are
  revised every few years.
