# Calibration: Black Grouper (Gulf of Mexico (Gulf of America))

Life-history targets (`data/*.csv`) are generated from the values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 1334 mm TL, K = 0.1432, t₀ = -0.903; L50 = 856 mm; M = 0.164 yr⁻¹; maximum age 33 y; sources: SEDAR 19: growth, max age; M = 5.4/tmax; LW FishBase (Campeche Bank, n=572); L50 856 mm TL (SEDAR 19); one stock for both councils (SEDAR 19); regional split of the stock not given in the assessment, 50/50 assumed). Replace them with the age, length and maturity data of SEDAR 19 (2010; Gulf & South Atlantic) where you have them.

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md). To test identifiability first, write synthetic versions of these files from a run at known parameter values (a twin experiment) and switch them on:

```bash
julia --project examples/SEDAR/make_synthetic_targets.jl examples/SEDAR/GulfOfMexico/BlackGrouper/calibration/calibration.csv --enable
```

Check one run, then calibrate (set `backend` in `calibration.csv` to `serial`, `local` or `slurm`; the SLURM job template is `examples/SEDAR/slurm_template.sh`):

```bash
julia run_calibration.jl examples/SEDAR/GulfOfMexico/BlackGrouper/calibration/calibration.csv --check
julia run_calibration.jl examples/SEDAR/GulfOfMexico/BlackGrouper/calibration/calibration.csv
```
