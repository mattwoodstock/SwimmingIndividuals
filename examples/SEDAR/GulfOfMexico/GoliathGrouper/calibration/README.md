# Calibration: Goliath Grouper (Gulf of Mexico (Gulf of America))

Life-history targets (`data/*.csv`) are generated from the APPROXIMATE values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 2000 mm TL, K = 0.13, t₀ = -0.5; L50 = 1100 mm; M = 0.12 yr⁻¹; maximum age 37 y). Replace them with the data of SEDAR 47 (2016).

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md).

```bash
julia run_calibration.jl examples/SEDAR/GulfOfMexico/GoliathGrouper/calibration/calibration.csv --check
```
