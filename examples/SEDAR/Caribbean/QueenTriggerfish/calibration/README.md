# Calibration: Queen Triggerfish (Eastern Caribbean (US Caribbean: Puerto Rico & USVI))

Life-history targets (`data/*.csv`) are generated from the APPROXIMATE values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 450 mm FL, K = 0.30, t₀ = -0.6; L50 = 200 mm; M = 0.30 yr⁻¹; maximum age 14 y). Replace them with the data of SEDAR 80 (2023).

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md). To test identifiability first, write synthetic versions of these files from a run at known parameter values (a twin experiment) and switch them on:

```bash
julia --project examples/SEDAR/make_synthetic_targets.jl examples/SEDAR/Caribbean/QueenTriggerfish/calibration/calibration.csv --enable
```

Check one run, then calibrate (set `backend` in `calibration.csv` to `serial`, `local` or `slurm`; the SLURM job template is `examples/SEDAR/slurm_template.sh`):

```bash
julia run_calibration.jl examples/SEDAR/Caribbean/QueenTriggerfish/calibration/calibration.csv --check
julia run_calibration.jl examples/SEDAR/Caribbean/QueenTriggerfish/calibration/calibration.csv
```
