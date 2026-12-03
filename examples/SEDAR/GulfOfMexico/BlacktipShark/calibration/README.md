# Calibration: Blacktip Shark (Gulf of Mexico (Gulf of America))

Life-history targets (`data/*.csv`) are generated from the APPROXIMATE values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 1600 mm TL, K = 0.21, t₀ = -1.5; L50 = 1250 mm; M = 0.15 yr⁻¹; maximum age 18 y). Replace them with the data of SEDAR 29 (2018 update; Gulf stock).

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md).

```bash
julia run_calibration.jl examples/SEDAR/GulfOfMexico/BlacktipShark/calibration/calibration.csv --check
```
