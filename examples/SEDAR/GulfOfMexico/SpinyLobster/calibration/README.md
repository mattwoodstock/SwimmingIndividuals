# Calibration: Spiny Lobster (Gulf of Mexico (Gulf of America))

Life-history targets (`data/*.csv`) are generated from the values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 183 mm CL, K = 0.24, t₀ = 0.44; L50 = 85 mm; M = 0.34 yr⁻¹; maximum age 16 y; sources: Growth, M, max age from SEDAR 57/91 (carapace length); L50 FishBase (Dry Tortugas); LW SeaLifeBase (Cuba); one stock for both councils (Gulf and South Atlantic spiny lobster FMP); regional split not given, 50/50 assumed; respiration: decapod mass-temperature model of Crear & Forteath (2000, Panulirus cygnus): log10 MO2 = 0.814 log10 W + 0.051 T - 2.075 (mg O2/h); molting growth with ~7% carapace increment per molt). Replace them with the age, length and maturity data of FWC SEDAR 8 update (2010) where you have them.

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md). To test identifiability first, write synthetic versions of these files from a run at known parameter values (a twin experiment) and switch them on:

```bash
julia --project examples/SEDAR/make_synthetic_targets.jl examples/SEDAR/GulfOfMexico/SpinyLobster/calibration/calibration.csv --enable
```

Check one run, then calibrate (set `backend` in `calibration.csv` to `serial`, `local` or `slurm`; the SLURM job template is `examples/SEDAR/slurm_template.sh`):

```bash
julia run_calibration.jl examples/SEDAR/GulfOfMexico/SpinyLobster/calibration/calibration.csv --check
julia run_calibration.jl examples/SEDAR/GulfOfMexico/SpinyLobster/calibration/calibration.csv
```
