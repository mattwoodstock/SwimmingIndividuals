# Calibration: Gag (Gulf of Mexico (Gulf of America))

Life-history targets (`data/*.csv`) are generated from the values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 1272 mm FL, K = 0.141, t₀ = -0.331; L50 = 572 mm; M = 0.159 yr⁻¹; maximum age 33 y; sources: SEDAR 72: growth, LW (gutted), M, max age, A50 3.9 -> L50; LW whole weight from SEDAR 72 SS inputs (8.75e-6 kg, 3.08)). Replace them with the age, length and maturity data of SEDAR 72 (2021) where you have them.

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md). To test identifiability first, write synthetic versions of these files from a run at known parameter values (a twin experiment) and switch them on:

```bash
julia --project examples/SEDAR/make_synthetic_targets.jl examples/SEDAR/GulfOfMexico/Gag/calibration/calibration.csv --enable
```

Check one run, then calibrate (set `backend` in `calibration.csv` to `serial`, `local` or `slurm`; the SLURM job template is `examples/SEDAR/slurm_template.sh`):

```bash
julia run_calibration.jl examples/SEDAR/GulfOfMexico/Gag/calibration/calibration.csv --check
julia run_calibration.jl examples/SEDAR/GulfOfMexico/Gag/calibration/calibration.csv
```
