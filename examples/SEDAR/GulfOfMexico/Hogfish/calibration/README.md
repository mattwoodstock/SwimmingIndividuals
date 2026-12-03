# Calibration: Hogfish (Gulf of Mexico (Gulf of America))

Life-history targets (`data/*.csv`) are generated from the APPROXIMATE values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 870 mm FL, K = 0.10, t₀ = -1.3; L50 = 180 mm; M = 0.18 yr⁻¹; maximum age 23 y). Replace them with the data of SEDAR 37 (2014; West Florida Shelf).

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md).

```bash
julia run_calibration.jl examples/SEDAR/GulfOfMexico/Hogfish/calibration/calibration.csv --check
```
