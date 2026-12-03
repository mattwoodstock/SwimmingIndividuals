# Calibration: Red Hind (Eastern Caribbean (US Caribbean: Puerto Rico & USVI))

Life-history targets (`data/*.csv`) are generated from the values in `examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = 515 mm TL, K = 0.101, t₀ = -2.944; L50 = 250 mm; M = 0.21 yr⁻¹; maximum age 22 y; sources: SEDAR 35: growth (Sadovy et al., Puerto Rico), M from tmax 18-22 (Hewitt & Hoenig)). Replace them with the age, length and maturity data of SEDAR 35 (2014) where you have them.

The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` and `data/length_comp.csv` (column layouts in docs/components/calibration.md). To test identifiability first, write synthetic versions of these files from a run at known parameter values (a twin experiment) and switch them on:

```bash
julia --project examples/SEDAR/make_synthetic_targets.jl examples/SEDAR/Caribbean/RedHind/calibration/calibration.csv --enable
```

Check one run, then calibrate (set `backend` in `calibration.csv` to `serial`, `local` or `slurm`; the SLURM job template is `examples/SEDAR/slurm_template.sh`):

```bash
julia run_calibration.jl examples/SEDAR/Caribbean/RedHind/calibration/calibration.csv --check
julia run_calibration.jl examples/SEDAR/Caribbean/RedHind/calibration/calibration.csv
```
