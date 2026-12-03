# Calibration: Scalloped Hammerhead (Gulf of Mexico (Gulf of America))

Life-history targets (`data/*.csv`) are generated from the APPROXIMATE values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 3000 mm TL, K = 0.10, t₀ = -2.0; L50 = 2000 mm; M = 0.10 yr⁻¹; maximum age 30 y). Replace them with the data of SEDAR 77 (2023; Atlantic & Gulf).

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md). To test identifiability first, write synthetic versions of these files from a run at known parameter values (a twin experiment) and switch them on:

```bash
julia --project examples/SEDAR/make_synthetic_targets.jl examples/SEDAR/GulfOfMexico/ScallopedHammerhead/calibration/calibration.csv --enable
```

Check one run, then calibrate (set `backend` in `calibration.csv` to `serial`, `local` or `slurm`; the SLURM job template is `examples/SEDAR/slurm_template.sh`):

```bash
julia run_calibration.jl examples/SEDAR/GulfOfMexico/ScallopedHammerhead/calibration/calibration.csv --check
julia run_calibration.jl examples/SEDAR/GulfOfMexico/ScallopedHammerhead/calibration/calibration.csv
```
