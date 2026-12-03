# Calibration: Gulf Menhaden (Gulf of Mexico (Gulf of America))

Life-history targets (`data/*.csv`) are generated from the values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 230 mm FL, K = 0.50, t₀ = -0.7; L50 = 150 mm; M = 1.1 yr⁻¹; maximum age 6 y; sources: SEDAR 97: M (ages 1-2), maturity at age 1; Linf set to match weight at age 4 (196 g); LW FishBase (Gulf, n=16495)). Replace them with the age, length and maturity data of SEDAR 97 (2024) where you have them.

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md). To test identifiability first, write synthetic versions of these files from a run at known parameter values (a twin experiment) and switch them on:

```bash
julia --project examples/SEDAR/make_synthetic_targets.jl examples/SEDAR/GulfOfMexico/GulfMenhaden/calibration/calibration.csv --enable
```

Check one run, then calibrate (set `backend` in `calibration.csv` to `serial`, `local` or `slurm`; the SLURM job template is `examples/SEDAR/slurm_template.sh`):

```bash
julia run_calibration.jl examples/SEDAR/GulfOfMexico/GulfMenhaden/calibration/calibration.csv --check
julia run_calibration.jl examples/SEDAR/GulfOfMexico/GulfMenhaden/calibration/calibration.csv
```
