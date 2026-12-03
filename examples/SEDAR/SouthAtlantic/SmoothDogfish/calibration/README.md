# Calibration: Smooth Dogfish (US South Atlantic)

Life-history targets (`data/*.csv`) are generated from the APPROXIMATE values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 1200 mm TL, K = 0.30, t₀ = -1.5; L50 = 850 mm; M = 0.25 yr⁻¹; maximum age 16 y). Replace them with the data of SEDAR 39 (2015; Atlantic stock).

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md).

```bash
julia run_calibration.jl examples/SEDAR/SouthAtlantic/SmoothDogfish/calibration/calibration.csv --check
```
