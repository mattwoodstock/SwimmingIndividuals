# Calibration: Blacktip Shark (US South Atlantic)

Life-history targets (`data/*.csv`) are generated from the APPROXIMATE values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 1600 mm TL, K = 0.18, t₀ = -1.5; L50 = 1250 mm; M = 0.15 yr⁻¹; maximum age 22 y). Replace them with the data of SEDAR 65 (2020; Atlantic stock).

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md).

```bash
julia run_calibration.jl examples/SEDAR/SouthAtlantic/BlacktipShark/calibration/calibration.csv --check
```
