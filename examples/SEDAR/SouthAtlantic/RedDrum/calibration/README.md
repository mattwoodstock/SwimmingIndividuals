# Calibration: Red Drum (US South Atlantic)

Life-history targets (`data/*.csv`) are generated from the APPROXIMATE values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 1000 mm TL, K = 0.20, t₀ = -0.5; L50 = 700 mm; M = 0.10 yr⁻¹; maximum age 40 y). Replace them with the data of SEDAR 44 (2015; southern Atlantic stock).

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md).

```bash
julia run_calibration.jl examples/SEDAR/SouthAtlantic/RedDrum/calibration/calibration.csv --check
```
