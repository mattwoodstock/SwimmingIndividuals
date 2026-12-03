# Calibration: King Mackerel (US South Atlantic)

Life-history targets (`data/*.csv`) are generated from the APPROXIMATE values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 1200 mm FL, K = 0.20, t₀ = -2.0; L50 = 650 mm; M = 0.16 yr⁻¹; maximum age 24 y). Replace them with the data of SEDAR 38 (2020 update; Atlantic migratory group).

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md).

```bash
julia run_calibration.jl examples/SEDAR/SouthAtlantic/KingMackerel/calibration/calibration.csv --check
```
