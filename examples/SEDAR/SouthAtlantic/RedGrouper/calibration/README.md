# Calibration: Red Grouper (US South Atlantic)

Life-history targets (`data/*.csv`) are generated from the values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 848 mm TL, K = 0.213, t₀ = -0.67; L50 = 443 mm; M = 0.14 yr⁻¹; maximum age 26 y; sources: SEDAR 53: growth, LW, M, max age; L50 = A50 2.8 y on the growth curve). Replace them with the age, length and maturity data of SEDAR 53 (2017) where you have them.

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md). To test identifiability first, write synthetic versions of these files from a run at known parameter values (a twin experiment) and switch them on:

```bash
julia --project examples/SEDAR/make_synthetic_targets.jl examples/SEDAR/SouthAtlantic/RedGrouper/calibration/calibration.csv --enable
```

Check one run, then calibrate (set `backend` in `calibration.csv` to `serial`, `local` or `slurm`; the SLURM job template is `examples/SEDAR/slurm_template.sh`):

```bash
julia run_calibration.jl examples/SEDAR/SouthAtlantic/RedGrouper/calibration/calibration.csv --check
julia run_calibration.jl examples/SEDAR/SouthAtlantic/RedGrouper/calibration/calibration.csv
```
