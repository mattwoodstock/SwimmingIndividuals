# Calibration: Snowy Grouper (US South Atlantic)

Life-history targets (`data/*.csv`) are generated from the values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 1065 mm TL, K = 0.094, t₀ = -2.88; L50 = 585 mm; M = 0.08 yr⁻¹; maximum age 56 y; sources: SEDAR 36 update: growth, M, max age; LW FishBase (SE US, n=120); L50 = A50 5.6 y on the growth curve). Replace them with the age, length and maturity data of SEDAR 36 (2021 update) where you have them.

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md). To test identifiability first, write synthetic versions of these files from a run at known parameter values (a twin experiment) and switch them on:

```bash
julia --project examples/SEDAR/make_synthetic_targets.jl examples/SEDAR/SouthAtlantic/SnowyGrouper/calibration/calibration.csv --enable
```

Check one run, then calibrate (set `backend` in `calibration.csv` to `serial`, `local` or `slurm`; the SLURM job template is `examples/SEDAR/slurm_template.sh`):

```bash
julia run_calibration.jl examples/SEDAR/SouthAtlantic/SnowyGrouper/calibration/calibration.csv --check
julia run_calibration.jl examples/SEDAR/SouthAtlantic/SnowyGrouper/calibration/calibration.csv
```
