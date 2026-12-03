# Calibration: Mutton Snapper (US South Atlantic)

Life-history targets (`data/*.csv`) are generated from the APPROXIMATE values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 860 mm FL, K = 0.16, t₀ = -0.6; L50 = 420 mm; M = 0.11 yr⁻¹; maximum age 40 y). Replace them with the data of SEDAR 79 (2023; Gulf & South Atlantic).

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md).

```bash
julia run_calibration.jl examples/SEDAR/SouthAtlantic/MuttonSnapper/calibration/calibration.csv --check
```
