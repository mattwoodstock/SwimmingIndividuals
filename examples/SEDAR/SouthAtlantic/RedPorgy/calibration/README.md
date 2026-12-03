# Calibration: Red Porgy (US South Atlantic)

Life-history targets (`data/*.csv`) are generated from the values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 423 mm TL, K = 0.3, t₀ = -1.47; L50 = 250 mm; M = 0.22 yr⁻¹; maximum age 25 y; sources: SEDAR 60: growth, M, max age; LW FishBase (NC-SE Florida, n=230)). Replace them with the age, length and maturity data of SEDAR 60 (2020) where you have them.

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md). To test identifiability first, write synthetic versions of these files from a run at known parameter values (a twin experiment) and switch them on:

```bash
julia --project examples/SEDAR/make_synthetic_targets.jl examples/SEDAR/SouthAtlantic/RedPorgy/calibration/calibration.csv --enable
```

Check one run, then calibrate (set `backend` in `calibration.csv` to `serial`, `local` or `slurm`; the SLURM job template is `examples/SEDAR/slurm_template.sh`):

```bash
julia run_calibration.jl examples/SEDAR/SouthAtlantic/RedPorgy/calibration/calibration.csv --check
julia run_calibration.jl examples/SEDAR/SouthAtlantic/RedPorgy/calibration/calibration.csv
```
