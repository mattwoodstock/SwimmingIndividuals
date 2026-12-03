# Calibration: Dusky Shark (Gulf of Mexico (Gulf of America))

Life-history targets (`data/*.csv`) are generated from the APPROXIMATE values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 3500 mm TL, K = 0.04, t₀ = -6.0; L50 = 2800 mm; M = 0.08 yr⁻¹; maximum age 42 y). Replace them with the data of SEDAR 21 (2016 update; Atlantic & Gulf stock).

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md).

```bash
julia run_calibration.jl examples/SEDAR/GulfOfMexico/DuskyShark/calibration/calibration.csv --check
```
