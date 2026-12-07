# Calibration: Queen Conch (Eastern Caribbean (US Caribbean: Puerto Rico & USVI))

Life-history targets (`data/*.csv`) are generated from the values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 251 mm SL, K = 0.47, t₀ = 0.0; L50 = 180 mm; M = 0.30 yr⁻¹; maximum age 30 y; sources: SEDAR 14: M; growth FishBase/SeaLifeBase (St. Croix, St. John; shell length); respiration: generic gastropod scaling (W^0.75, Q10 = 2; ~0.01 mg O2/g/h at 26 C, assumed); shell growth stops at maturity (flared lip); grazes algae and detritus on seagrass and sand). Replace them with the age, length and maturity data of SEDAR 14 (2007) where you have them.

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md). To test identifiability first, write synthetic versions of these files from a run at known parameter values (a twin experiment) and switch them on:

```bash
julia --project examples/SEDAR/make_synthetic_targets.jl examples/SEDAR/Caribbean/QueenConch/calibration/calibration.csv --enable
```

Check one run, then calibrate (set `backend` in `calibration.csv` to `serial`, `local` or `slurm`; the SLURM job template is `examples/SEDAR/slurm_template.sh`):

```bash
julia run_calibration.jl examples/SEDAR/Caribbean/QueenConch/calibration/calibration.csv --check
julia run_calibration.jl examples/SEDAR/Caribbean/QueenConch/calibration/calibration.csv
```
