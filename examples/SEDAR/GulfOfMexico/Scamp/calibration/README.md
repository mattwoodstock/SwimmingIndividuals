# Calibration: Scamp (Gulf of Mexico (Gulf of America))

Life-history targets (`data/*.csv`) are generated from the values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 702 mm FL, K = 0.134, t₀ = -1.762; L50 = 350 mm; M = 0.155 yr⁻¹; maximum age 34 y; sources: SEDAR 68OA: growth, LW (gutted), M, max age, spawning; L50 = A50 3.41 y on the growth curve (363.7 mm TL, SEDAR 68)). Replace them with the age, length and maturity data of SEDAR 68OA (2022) where you have them.

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md). To test identifiability first, write synthetic versions of these files from a run at known parameter values (a twin experiment) and switch them on:

```bash
julia --project examples/SEDAR/make_synthetic_targets.jl examples/SEDAR/GulfOfMexico/Scamp/calibration/calibration.csv --enable
```

Check one run, then calibrate (set `backend` in `calibration.csv` to `serial`, `local` or `slurm`; the SLURM job template is `examples/SEDAR/slurm_template.sh`):

```bash
julia run_calibration.jl examples/SEDAR/GulfOfMexico/Scamp/calibration/calibration.csv --check
julia run_calibration.jl examples/SEDAR/GulfOfMexico/Scamp/calibration/calibration.csv
```
