# Calibration: Golden Tilefish (US South Atlantic)

Life-history targets (`data/*.csv`) are generated from the values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 830 mm TL, K = 0.2048, t₀ = -0.5; L50 = 344 mm; M = 0.135 yr⁻¹; maximum age 40 y; sources: SEDAR 89: growth, M, max age (TL); LW SEDAR 89 (WW = 3.966e-6 TL^3.159, g mm)). Replace them with the age, length and maturity data of SEDAR 89 (2024) where you have them.

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md). To test identifiability first, write synthetic versions of these files from a run at known parameter values (a twin experiment) and switch them on:

```bash
julia --project examples/SEDAR/make_synthetic_targets.jl examples/SEDAR/SouthAtlantic/GoldenTilefish/calibration/calibration.csv --enable
```

Check one run, then calibrate (set `backend` in `calibration.csv` to `serial`, `local` or `slurm`; the SLURM job template is `examples/SEDAR/slurm_template.sh`):

```bash
julia run_calibration.jl examples/SEDAR/SouthAtlantic/GoldenTilefish/calibration/calibration.csv --check
julia run_calibration.jl examples/SEDAR/SouthAtlantic/GoldenTilefish/calibration/calibration.csv
```
