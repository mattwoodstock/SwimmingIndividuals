# Calibration: Stoplight Parrotfish (Eastern Caribbean (US Caribbean: Puerto Rico & USVI))

Life-history targets (`data/*.csv`) are generated from the APPROXIMATE values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 400 mm FL, K = 0.40, t₀ = -0.5; L50 = 200 mm; M = 0.50 yr⁻¹; maximum age 9 y). Replace them with the data of SEDAR 84 (2024; PR/STT/STX).

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md).

```bash
julia run_calibration.jl examples/SEDAR/Caribbean/StoplightParrotfish/calibration/calibration.csv --check
```
