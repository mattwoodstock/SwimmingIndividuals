# Calibration: Blueline Tilefish (US South Atlantic)

Life-history targets (`data/*.csv`) are generated from the APPROXIMATE values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 730 mm FL, K = 0.10, t₀ = -3.0; L50 = 450 mm; M = 0.10 yr⁻¹; maximum age 43 y). Replace them with the data of SEDAR 50 (2017).

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md).

```bash
julia run_calibration.jl examples/SEDAR/SouthAtlantic/BluelineTilefish/calibration/calibration.csv --check
```
