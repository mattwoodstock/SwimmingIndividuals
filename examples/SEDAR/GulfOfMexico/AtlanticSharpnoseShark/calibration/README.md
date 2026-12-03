# Calibration: Atlantic Sharpnose Shark (Gulf of Mexico (Gulf of America))

Life-history targets (`data/*.csv`) are generated from the values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 798 mm FL, K = 0.64, t₀ = -0.8; L50 = 625 mm; M = 0.30 yr⁻¹; maximum age 18 y; sources: SEDAR 34: Gulf growth, L50, max age (FL); LW FishBase (Atlantic coast, TL->FL)). Replace them with the age, length and maturity data of SEDAR 34 (2013; Gulf stock) where you have them.

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md). To test identifiability first, write synthetic versions of these files from a run at known parameter values (a twin experiment) and switch them on:

```bash
julia --project examples/SEDAR/make_synthetic_targets.jl examples/SEDAR/GulfOfMexico/AtlanticSharpnoseShark/calibration/calibration.csv --enable
```

Check one run, then calibrate (set `backend` in `calibration.csv` to `serial`, `local` or `slurm`; the SLURM job template is `examples/SEDAR/slurm_template.sh`):

```bash
julia run_calibration.jl examples/SEDAR/GulfOfMexico/AtlanticSharpnoseShark/calibration/calibration.csv --check
julia run_calibration.jl examples/SEDAR/GulfOfMexico/AtlanticSharpnoseShark/calibration/calibration.csv
```
