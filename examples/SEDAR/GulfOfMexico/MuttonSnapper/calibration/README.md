# Calibration: Mutton Snapper (Gulf of Mexico (Gulf of America))

Life-history targets (`data/*.csv`) are generated from the values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 847 mm TL, K = 0.163, t₀ = -1.115; L50 = 422 mm; M = 0.129 yr⁻¹; maximum age 42 y; sources: SEDAR 79: growth (TL), LW (TLmax), L50 422 mm TL, max age 42, M = 5.4/tmax (longevity estimate), spawning (core Apr-Jul); size limit 18 in TL; one stock for both councils: ABC apportioned 82% South Atlantic, 18% Gulf (SEDAR 79)). Replace them with the age, length and maturity data of SEDAR 79 (2023; Gulf & South Atlantic) where you have them.

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md). To test identifiability first, write synthetic versions of these files from a run at known parameter values (a twin experiment) and switch them on:

```bash
julia --project examples/SEDAR/make_synthetic_targets.jl examples/SEDAR/GulfOfMexico/MuttonSnapper/calibration/calibration.csv --enable
```

Check one run, then calibrate (set `backend` in `calibration.csv` to `serial`, `local` or `slurm`; the SLURM job template is `examples/SEDAR/slurm_template.sh`):

```bash
julia run_calibration.jl examples/SEDAR/GulfOfMexico/MuttonSnapper/calibration/calibration.csv --check
julia run_calibration.jl examples/SEDAR/GulfOfMexico/MuttonSnapper/calibration/calibration.csv
```
