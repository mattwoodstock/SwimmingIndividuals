# Calibration: Cobia (US South Atlantic)

Life-history targets (`data/*.csv`) are generated from the APPROXIMATE values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 1300 mm FL, K = 0.25, t₀ = -1.0; L50 = 650 mm; M = 0.24 yr⁻¹; maximum age 16 y). Replace them with the data of SEDAR 58 (2020; Atlantic).

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md).

```bash
julia run_calibration.jl examples/SEDAR/SouthAtlantic/Cobia/calibration/calibration.csv --check
```
