# Calibration: Atlantic Sharpnose Shark (Gulf of Mexico (Gulf of America))

Life-history targets (`data/*.csv`) are generated from the APPROXIMATE values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 900 mm TL, K = 0.50, t₀ = -0.8; L50 = 700 mm; M = 0.30 yr⁻¹; maximum age 12 y). Replace them with the data of SEDAR 34 (2013; Gulf stock).

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md).

```bash
julia run_calibration.jl examples/SEDAR/GulfOfMexico/AtlanticSharpnoseShark/calibration/calibration.csv --check
```
