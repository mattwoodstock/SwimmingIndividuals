# Calibration: Gray Triggerfish (US South Atlantic)

Life-history targets (`data/*.csv`) are generated from the APPROXIMATE values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 520 mm FL, K = 0.25, t₀ = -0.8; L50 = 180 mm; M = 0.28 yr⁻¹; maximum age 15 y). Replace them with the data of SEDAR 41 (2016).

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md).

```bash
julia run_calibration.jl examples/SEDAR/SouthAtlantic/GrayTriggerfish/calibration/calibration.csv --check
```
