# Calibration: Yellowtail Snapper (Eastern Caribbean (US Caribbean: Puerto Rico & USVI))

Life-history targets (`data/*.csv`) are generated from the values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 508 mm FL, K = 0.12, t₀ = -2.73; L50 = 194 mm; M = 0.32 yr⁻¹; maximum age 17 y; sources: SEDAR 84: growth, LW, L50, max age; M = 5.4/tmax; size limit 12 in TL -> FL (SEDAR 96 conversion)). Replace them with the age, length and maturity data of SEDAR 84 (2025; PR/STT/STX) where you have them.

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md). To test identifiability first, write synthetic versions of these files from a run at known parameter values (a twin experiment) and switch them on:

```bash
julia --project examples/SEDAR/make_synthetic_targets.jl examples/SEDAR/Caribbean/YellowtailSnapper/calibration/calibration.csv --enable
```

Check one run, then calibrate (set `backend` in `calibration.csv` to `serial`, `local` or `slurm`; the SLURM job template is `examples/SEDAR/slurm_template.sh`):

```bash
julia run_calibration.jl examples/SEDAR/Caribbean/YellowtailSnapper/calibration/calibration.csv --check
julia run_calibration.jl examples/SEDAR/Caribbean/YellowtailSnapper/calibration/calibration.csv
```
