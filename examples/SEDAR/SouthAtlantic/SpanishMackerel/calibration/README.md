# Calibration: Spanish Mackerel (US South Atlantic)

Life-history targets (`data/*.csv`) are generated from the values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 583 mm FL, K = 0.6, t₀ = -0.5; L50 = 350 mm; M = 0.35 yr⁻¹; maximum age 12 y; sources: SEDAR 78: growth, M, max age; LW from SEDAR 81). Replace them with the age, length and maturity data of SEDAR 78 (2022; Atlantic) where you have them.

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md). To test identifiability first, write synthetic versions of these files from a run at known parameter values (a twin experiment) and switch them on:

```bash
julia --project examples/SEDAR/make_synthetic_targets.jl examples/SEDAR/SouthAtlantic/SpanishMackerel/calibration/calibration.csv --enable
```

Check one run, then calibrate (set `backend` in `calibration.csv` to `serial`, `local` or `slurm`; the SLURM job template is `examples/SEDAR/slurm_template.sh`):

```bash
julia run_calibration.jl examples/SEDAR/SouthAtlantic/SpanishMackerel/calibration/calibration.csv --check
julia run_calibration.jl examples/SEDAR/SouthAtlantic/SpanishMackerel/calibration/calibration.csv
```
