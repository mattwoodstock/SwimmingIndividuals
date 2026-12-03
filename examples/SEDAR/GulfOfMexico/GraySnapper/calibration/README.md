# Calibration: Gray Snapper (Gulf of Mexico (Gulf of America))

Life-history targets (`data/*.csv`) are generated from the APPROXIMATE values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 700 mm TL, K = 0.13, t₀ = -1.0; L50 = 250 mm; M = 0.15 yr⁻¹; maximum age 28 y). Replace them with the data of SEDAR 75 (2022).

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md).

```bash
julia run_calibration.jl examples/SEDAR/GulfOfMexico/GraySnapper/calibration/calibration.csv --check
```
