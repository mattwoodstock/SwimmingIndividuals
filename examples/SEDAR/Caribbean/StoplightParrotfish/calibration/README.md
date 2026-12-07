# Calibration: Stoplight Parrotfish (Eastern Caribbean (US Caribbean: Puerto Rico & USVI))

Life-history targets (`data/*.csv`) are generated from the values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 338 mm FL, K = 0.33, t₀ = -0.52; L50 = 200 mm; M = 0.27 yr⁻¹; maximum age 20 y; sources: SEDAR 84: growth, max age, largest fish, M = 5.4/tmax (as in SEDAR 84); LW FishBase (St. Croix, n=1693); grazes algal turf on reef and hard bottom (Graze_* traits)). Replace them with the age, length and maturity data of SEDAR 84 (2025; PR/STT/STX) where you have them.

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md). To test identifiability first, write synthetic versions of these files from a run at known parameter values (a twin experiment) and switch them on:

```bash
julia --project examples/SEDAR/make_synthetic_targets.jl examples/SEDAR/Caribbean/StoplightParrotfish/calibration/calibration.csv --enable
```

Check one run, then calibrate (set `backend` in `calibration.csv` to `serial`, `local` or `slurm`; the SLURM job template is `examples/SEDAR/slurm_template.sh`):

```bash
julia run_calibration.jl examples/SEDAR/Caribbean/StoplightParrotfish/calibration/calibration.csv --check
julia run_calibration.jl examples/SEDAR/Caribbean/StoplightParrotfish/calibration/calibration.csv
```
