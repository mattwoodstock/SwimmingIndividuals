# Calibration: Yellowedge Grouper (Gulf of Mexico (Gulf of America))

Life-history targets (`data/*.csv`) are generated from the APPROXIMATE values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 1000 mm TL, K = 0.08, t₀ = -1.5; L50 = 500 mm; M = 0.06 yr⁻¹; maximum age 85 y). Replace them with the data of SEDAR 85 (2023).

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md).

```bash
julia run_calibration.jl examples/SEDAR/GulfOfMexico/YellowedgeGrouper/calibration/calibration.csv --check
```
