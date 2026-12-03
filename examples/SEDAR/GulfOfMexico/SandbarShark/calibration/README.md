# Calibration: Sandbar Shark (Gulf of Mexico (Gulf of America))

Life-history targets (`data/*.csv`) are generated from the values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 1833 mm FL, K = 0.124, t₀ = -3.098; L50 = 1530 mm; M = 0.117 yr⁻¹; maximum age 31 y; sources: SEDAR 54: female growth, LW, L50, adult M, max age (FL)). Replace them with the age, length and maturity data of SEDAR 54 (2017; Atlantic & Gulf stock) where you have them.

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md). To test identifiability first, write synthetic versions of these files from a run at known parameter values (a twin experiment) and switch them on:

```bash
julia --project examples/SEDAR/make_synthetic_targets.jl examples/SEDAR/GulfOfMexico/SandbarShark/calibration/calibration.csv --enable
```

Check one run, then calibrate (set `backend` in `calibration.csv` to `serial`, `local` or `slurm`; the SLURM job template is `examples/SEDAR/slurm_template.sh`):

```bash
julia run_calibration.jl examples/SEDAR/GulfOfMexico/SandbarShark/calibration/calibration.csv --check
julia run_calibration.jl examples/SEDAR/GulfOfMexico/SandbarShark/calibration/calibration.csv
```
