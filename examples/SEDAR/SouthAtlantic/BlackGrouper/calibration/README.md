# Calibration: Black Grouper (US South Atlantic)

Life-history targets (`data/*.csv`) are generated from the APPROXIMATE values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 1350 mm TL, K = 0.14, t₀ = -0.6; L50 = 820 mm; M = 0.13 yr⁻¹; maximum age 33 y). Replace them with the data of SEDAR 19 (2010; Gulf & South Atlantic).

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md).

```bash
julia run_calibration.jl examples/SEDAR/SouthAtlantic/BlackGrouper/calibration/calibration.csv --check
```
