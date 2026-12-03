# Red Snapper calibration example

This example calibrates five parameters of the `examples/RedSnapper` scenario with ABC-SMC and a GP emulator. For the method and every option, see `docs/components/calibration.md`.

| Parameter | Address | Prior |
|---|---|---|
| Background natural mortality | `traits:Red Snapper:M` | lognormal (median 0.094 yr⁻¹, σlog 0.4), 0.02–0.4 |
| Hatch survival (recruitment) | `traits:Red Snapper:Hatch_Survival` | log-uniform 0.001–0.1 |
| Activity multiplier (bioenergetics) | `traits:Red Snapper:Activity_Mult` | uniform 1.0–2.5 |
| Commercial selectivity L50 (mm) | `fishery:Comm_IFQ_VerticalLine:L50` | normal(380, 40), 250–520 |
| Platform attraction, adults | `benthic_pref:species=Red Snapper&structure_type=platform:attraction` | log-uniform 10–500 |

## Targets (`targets.csv`)

Enabled by default (life history):

| Target | File | Source / status |
|---|---|---|
| Length at age | `data/length_at_age.csv` | von Bertalanffy curve with L∞ ≈ 856 mm, K ≈ 0.19, t₀ ≈ −0.39, approximating published Gulf red snapper growth (SEDAR 52). **Approximate: replace with the assessment's growth data or your own otolith data.** |
| Maturity at length | `data/maturity.csv` | Logistic, L50 ≈ 300 mm. **Approximate: replace with assessment values.** |
| Natural mortality | `data/natural_mortality.csv` | M ≈ 0.094 yr⁻¹ (SEDAR 52 scale) |
| Maximum age | `data/max_age.csv` | 99th percentile of model ages ≈ 40 years (oldest recorded fish ≈ 57) |
| Depth use | `data/depth_use.csv` | Illustrative adult depth distribution on the northern Gulf shelf. **Replace with survey or telemetry data.** |

Disabled until you add data (time series):

| Target | File |
|---|---|
| Survey index | `data/synthetic_index.csv` |
| Commercial landings | `data/synthetic_landings.csv` |
| Catch length composition | `data/synthetic_length_comp.csv` |
| Structure association | `data/synthetic_habitat_use.csv` |

The time-series files are **synthetic**. `make_synthetic_targets.jl` creates them in a *twin experiment*: it runs the scenario at known "true" values (M = 0.094, hatch survival = 0.01, activity = 1.5, L50 = 380 mm, platform attraction = 150) and adds observation noise. A calibration against them should recover those values, which tests whether the parameters are identifiable before you use real data. To use real data, replace the files with NOAA/SEDAR survey indices, landings and length compositions in the same column layout, rename them, and set `enabled=1`.

## Run

From the repository root:

```bash
julia run_calibration.jl examples/RedSnapper/calibration/calibration.csv --check
```

```bash
julia --project examples/RedSnapper/calibration/make_synthetic_targets.jl --enable
```

```bash
julia run_calibration.jl examples/RedSnapper/calibration/calibration.csv
```

The default settings run 4 local workers with 2 threads each, 48 particles and up to 6 generations. Early generations use 1-year runs, then 2 years, then 3 (`nts_schedule = 1460;2920;4380` at 6-h steps). To use several GPUs, set `gpus,0;1;2;3` and `workers,4`. On a cluster, set `backend,slurm`, edit `slurm_template.sh` for your partition, account and GPU lines, and run the controller on a login or interactive node.

Results go to `examples/RedSnapper/calibration/results/`. That folder is ignored by git. It contains `posterior_summary.csv`, `particles_gen*.csv`, `plots/`, and runnable `best_fit/median` and `best_fit/best` scenarios.
