# Calibration: Spiny Lobster (US South Atlantic)

Life-history targets (`data/*.csv`) are generated from the APPROXIMATE values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 190 mm CL, K = 0.20, t₀ = 0.0; L50 = 75 mm; M = 0.34 yr⁻¹; maximum age 20 y). Replace them with the data of SEDAR 8 (2005 update; Gulf & South Atlantic).

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md).

```bash
julia run_calibration.jl examples/SEDAR/SouthAtlantic/SpinyLobster/calibration/calibration.csv --check
```
