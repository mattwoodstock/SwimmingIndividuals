# Calibration: Mutton Snapper (Eastern Caribbean (US Caribbean: Puerto Rico & USVI))

Life-history targets (`data/*.csv`) are generated from the APPROXIMATE values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 860 mm FL, K = 0.16, t₀ = -0.6; L50 = 420 mm; M = 0.14 yr⁻¹; maximum age 29 y). Replace them with the data of SEDAR 26 (2011; Caribbean).

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md).

```bash
julia run_calibration.jl examples/SEDAR/Caribbean/MuttonSnapper/calibration/calibration.csv --check
```
