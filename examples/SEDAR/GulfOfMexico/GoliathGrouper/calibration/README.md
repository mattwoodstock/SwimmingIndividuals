# Calibration: Goliath Grouper (Gulf of Mexico (Gulf of America))

Life-history targets (`data/*.csv`) are generated from the values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 2010 mm TL, K = 0.126, t₀ = -0.49; L50 = 1200 mm; M = 0.18 yr⁻¹; maximum age 37 y; sources: SEDAR 47: M, max age, female maturity, spawning; growth and LW FishBase (eastern Gulf); one stock for both councils (SEDAR 47, southeastern US); regional split not given, 50/50 assumed). Replace them with the age, length and maturity data of SEDAR 47 (2016) where you have them.

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md). To test identifiability first, write synthetic versions of these files from a run at known parameter values (a twin experiment) and switch them on:

```bash
julia --project examples/SEDAR/make_synthetic_targets.jl examples/SEDAR/GulfOfMexico/GoliathGrouper/calibration/calibration.csv --enable
```

Check one run, then calibrate (set `backend` in `calibration.csv` to `serial`, `local` or `slurm`; the SLURM job template is `examples/SEDAR/slurm_template.sh`):

```bash
julia run_calibration.jl examples/SEDAR/GulfOfMexico/GoliathGrouper/calibration/calibration.csv --check
julia run_calibration.jl examples/SEDAR/GulfOfMexico/GoliathGrouper/calibration/calibration.csv
```
