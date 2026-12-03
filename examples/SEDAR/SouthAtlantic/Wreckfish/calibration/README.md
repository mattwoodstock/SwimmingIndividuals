# Calibration: Wreckfish (US South Atlantic)

Life-history targets (`data/*.csv`) are generated from the APPROXIMATE values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 1600 mm TL, K = 0.07, t₀ = -5.0; L50 = 800 mm; M = 0.08 yr⁻¹; maximum age 76 y). Replace them with the data of SAFMC wreckfish assessment (verify SEDAR number).

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md).

```bash
julia run_calibration.jl examples/SEDAR/SouthAtlantic/Wreckfish/calibration/calibration.csv --check
```
