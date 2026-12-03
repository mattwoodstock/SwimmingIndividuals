# Calibration: Snowy Grouper (US South Atlantic)

Life-history targets (`data/*.csv`) are generated from the APPROXIMATE values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 1100 mm TL, K = 0.08, t₀ = -1.5; L50 = 550 mm; M = 0.08 yr⁻¹; maximum age 56 y). Replace them with the data of SEDAR 36 (2021 update).

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md).

```bash
julia run_calibration.jl examples/SEDAR/SouthAtlantic/SnowyGrouper/calibration/calibration.csv --check
```
