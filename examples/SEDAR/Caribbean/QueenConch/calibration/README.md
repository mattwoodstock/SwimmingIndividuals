# Calibration: Queen Conch (Eastern Caribbean (US Caribbean: Puerto Rico & USVI))

Life-history targets (`data/*.csv`) are generated from the APPROXIMATE values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 250 mm SL, K = 0.40, t₀ = 0.0; L50 = 180 mm; M = 0.30 yr⁻¹; maximum age 30 y). Replace them with the data of SEDAR 26 (2011) and CFMC conch evaluations.

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md).

```bash
julia run_calibration.jl examples/SEDAR/Caribbean/QueenConch/calibration/calibration.csv --check
```
