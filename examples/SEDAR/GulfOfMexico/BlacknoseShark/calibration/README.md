# Calibration: Blacknose Shark (Gulf of Mexico (Gulf of America))

Life-history targets (`data/*.csv`) are generated from the APPROXIMATE values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 1300 mm TL, K = 0.20, t₀ = -2.0; L50 = 950 mm; M = 0.20 yr⁻¹; maximum age 16 y). Replace them with the data of SEDAR 21 (2011; Gulf stock).

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md).

```bash
julia run_calibration.jl examples/SEDAR/GulfOfMexico/BlacknoseShark/calibration/calibration.csv --check
```
