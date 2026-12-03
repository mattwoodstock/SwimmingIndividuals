# Calibration: Atlantic Menhaden (US South Atlantic)

Life-history targets (`data/*.csv`) are generated from the APPROXIMATE values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 330 mm FL, K = 0.40, t₀ = -0.5; L50 = 200 mm; M = 0.50 yr⁻¹; maximum age 10 y). Replace them with the data of SEDAR 69 (2020; coastwide).

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md).

```bash
julia run_calibration.jl examples/SEDAR/SouthAtlantic/AtlanticMenhaden/calibration/calibration.csv --check
```
