# Calibration: Yellowtail Snapper (Gulf of Mexico (Gulf of America))

Life-history targets (`data/*.csv`) are generated from the values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 423 mm FL, K = 0.207, t₀ = -1.636; L50 = 200 mm; M = 0.223 yr⁻¹; maximum age 20 y; sources: SEDAR 64/96: growth, LW, M, max age; size limit 12 in TL -> FL (SEDAR 96 FL = 12.66 + 0.7711 TLmax); one stock for both councils: ABC apportioned 75% South Atlantic, 25% Gulf (SEDAR 96)). Replace them with the age, length and maturity data of SEDAR 96 (2025; SE US) where you have them.

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md). To test identifiability first, write synthetic versions of these files from a run at known parameter values (a twin experiment) and switch them on:

```bash
julia --project examples/SEDAR/make_synthetic_targets.jl examples/SEDAR/GulfOfMexico/YellowtailSnapper/calibration/calibration.csv --enable
```

Check one run, then calibrate (set `backend` in `calibration.csv` to `serial`, `local` or `slurm`; the SLURM job template is `examples/SEDAR/slurm_template.sh`):

```bash
julia run_calibration.jl examples/SEDAR/GulfOfMexico/YellowtailSnapper/calibration/calibration.csv --check
julia run_calibration.jl examples/SEDAR/GulfOfMexico/YellowtailSnapper/calibration/calibration.csv
```
