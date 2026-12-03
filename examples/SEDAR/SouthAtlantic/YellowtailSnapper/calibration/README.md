# Calibration: Yellowtail Snapper (US South Atlantic)

Life-history targets (`data/*.csv`) are generated from the APPROXIMATE values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 450 mm FL, K = 0.20, t₀ = -1.3; L50 = 200 mm; M = 0.20 yr⁻¹; maximum age 28 y). Replace them with the data of SEDAR 64 (2020; SE US).

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md).

```bash
julia run_calibration.jl examples/SEDAR/SouthAtlantic/YellowtailSnapper/calibration/calibration.csv --check
```
