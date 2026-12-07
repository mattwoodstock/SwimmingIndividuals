# Calibration: King Mackerel (Gulf of Mexico (Gulf of America))

Life-history targets (`data/*.csv`) are generated from the values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 1123 mm FL, K = 0.361, t₀ = -0.07; L50 = 581 mm; M = 0.174 yr⁻¹; maximum age 26 y; sources: SEDAR 38: female growth estimated in the SS base model (L at Amax 112.3 cm FL, K 0.361, L 21 cm at age 0.5 -> t0 -0.07), LW, L50 58.1 cm FL, M, max age, spawning). Replace them with the age, length and maturity data of SEDAR 38 (2014; Gulf migratory group) where you have them.

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md). To test identifiability first, write synthetic versions of these files from a run at known parameter values (a twin experiment) and switch them on:

```bash
julia --project examples/SEDAR/make_synthetic_targets.jl examples/SEDAR/GulfOfMexico/KingMackerel/calibration/calibration.csv --enable
```

Check one run, then calibrate (set `backend` in `calibration.csv` to `serial`, `local` or `slurm`; the SLURM job template is `examples/SEDAR/slurm_template.sh`):

```bash
julia run_calibration.jl examples/SEDAR/GulfOfMexico/KingMackerel/calibration/calibration.csv --check
julia run_calibration.jl examples/SEDAR/GulfOfMexico/KingMackerel/calibration/calibration.csv
```
