# Calibration: Cobia (Gulf of Mexico (Gulf of America))

Life-history targets (`data/*.csv`) are generated from the APPROXIMATE values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 1300 mm FL, K = 0.30, t₀ = -1.0; L50 = 650 mm; M = 0.30 yr⁻¹; maximum age 14 y). Replace them with the data of SEDAR 28 (2013).

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md).

```bash
julia run_calibration.jl examples/SEDAR/GulfOfMexico/Cobia/calibration/calibration.csv --check
```
