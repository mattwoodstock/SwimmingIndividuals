# Calibration: Red Snapper (Gulf of Mexico (Gulf of America))

Life-history targets (`data/*.csv`) are generated from the values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 879 mm FL, K = 0.132, t₀ = -1.38; L50 = 283 mm; M = 0.104 yr⁻¹; maximum age 57 y; sources: SEDAR 74: central-subregion growth, M, maturity, spawning; LW FishBase (Florida); size limit 16 in TL -> FL (SEDAR 74 FL = 0.926 MTL + 0.138)). Replace them with the age, length and maturity data of SEDAR 74 (2023) where you have them.

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md). To test identifiability first, write synthetic versions of these files from a run at known parameter values (a twin experiment) and switch them on:

```bash
julia --project examples/SEDAR/make_synthetic_targets.jl examples/SEDAR/GulfOfMexico/RedSnapper/calibration/calibration.csv --enable
```

Check one run, then calibrate (set `backend` in `calibration.csv` to `serial`, `local` or `slurm`; the SLURM job template is `examples/SEDAR/slurm_template.sh`):

```bash
julia run_calibration.jl examples/SEDAR/GulfOfMexico/RedSnapper/calibration/calibration.csv --check
julia run_calibration.jl examples/SEDAR/GulfOfMexico/RedSnapper/calibration/calibration.csv
```
