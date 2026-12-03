# Calibration: Sandbar Shark (Gulf of Mexico (Gulf of America))

Life-history targets (`data/*.csv`) are generated from the APPROXIMATE values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 1900 mm TL, K = 0.09, t₀ = -3.0; L50 = 1500 mm; M = 0.10 yr⁻¹; maximum age 31 y). Replace them with the data of SEDAR 54 (2017; Atlantic & Gulf stock).

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md).

```bash
julia run_calibration.jl examples/SEDAR/GulfOfMexico/SandbarShark/calibration/calibration.csv --check
```
