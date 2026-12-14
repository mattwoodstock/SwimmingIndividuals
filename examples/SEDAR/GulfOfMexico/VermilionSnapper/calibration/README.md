# Calibration: Vermilion Snapper (Gulf of Mexico (Gulf of America))

Life-history targets (`data/*.csv`) are generated from the values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 344 mm FL, K = 0.325, t₀ = -0.795; L50 = 141 mm; M = 0.25 yr⁻¹; maximum age 26 y; sources: SEDAR 67: growth, LW, M, spawning; L50 14.1 cm FL (SEDAR 67 Table 2); size limit 10 in TL -> FL (SEDAR 67 FL = 0.8876 TL + 1.98)). Replace them with the age, length and maturity data of SEDAR 67 (2020) where you have them.

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md). To test identifiability first, write synthetic versions of these files from a run at known parameter values (a twin experiment) and switch them on:

```bash
julia --project examples/SEDAR/make_synthetic_targets.jl examples/SEDAR/GulfOfMexico/VermilionSnapper/calibration/calibration.csv --enable
```

Check one run, then calibrate (set `backend` in `calibration.csv` to `serial`, `local` or `slurm`; the SLURM job template is `examples/SEDAR/slurm_template.sh`):

```bash
julia run_calibration.jl examples/SEDAR/GulfOfMexico/VermilionSnapper/calibration/calibration.csv --check
julia run_calibration.jl examples/SEDAR/GulfOfMexico/VermilionSnapper/calibration/calibration.csv
```
