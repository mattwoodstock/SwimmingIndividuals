---
title: "Calibration to Field Data"
---

The `SwimmingIndividuals.Calibration` submodule fits model parameters to field data. Targets can be life-history information (growth, maturity, longevity, natural mortality), time series (survey indices, landings, discards), size or age compositions, and spatial or diet patterns. You choose which targets to use and how much each one counts. Each candidate parameter set is a full model run, so the method needs no likelihood and works with any model output.

The method is **Approximate Bayesian Computation with Sequential Monte Carlo (ABC-SMC)**, sped up by a **Gaussian-process (GP) emulator**. The result is a posterior distribution for each parameter, not just a single best value, so parameter uncertainty can be carried into scenario projections.

```julia
using SwimmingIndividuals
particles, summary = calibrate("examples/SEDAR/GulfOfMexico/RedSnapper/calibration/calibration.csv")
```

Or from the terminal:

```bash
julia run_calibration.jl examples/SEDAR/GulfOfMexico/RedSnapper/calibration/calibration.csv --check   # one run, per-target discrepancies
```

```bash
julia run_calibration.jl examples/SEDAR/GulfOfMexico/RedSnapper/calibration/calibration.csv           # full calibration
```

## How it works

1. **Generation 0.** `n_particles` parameter sets are drawn from the priors and simulated.
2. **Generation g ≥ 1.** The tolerance ε is the `alpha` quantile (default 0.5) of the previous generation's distances. A candidate is made by resampling a previous particle according to its weight and perturbing it with a Gaussian kernel. The kernel's covariance is twice the weighted covariance of the previous particles, on the log scale for `log_scale` parameters. Candidates outside the prior support are rejected. The rest are simulated in parallel batches, and a candidate is accepted when its distance is ≤ ε. Accepted particles get importance weights *w ∝ π(θ) / Σⱼ wⱼ K(θ | θⱼ)*.
3. **Stopping.** The calibration stops after `n_generations`, when ε ≤ `epsilon_target`, when the acceptance rate falls below `min_acceptance`, or after `max_simulations` runs.

**Emulator screening.** From generation 1 onward, a GP with an ARD squared-exponential kernel is fitted to log(distance) over every simulation so far (inputs are the parameters mapped to [0, 1] by their prior CDF). A candidate is simulated only if the emulator gives P(distance ≤ ε) ≥ `emulator_pmin`. This skips runs that are almost certain to be rejected. The emulator never accepts a particle: every accepted particle has a real simulated distance, so screening saves compute without changing what ABC accepts. Set `emulator,0` to turn it off.

**Short runs and overrides.** Each candidate is a lightweight copy of the base scenario (`runs/g<k>/sim<n>/`). It contains only the CSVs with edited values plus a `files.csv` that points at every other input in place. The run-control settings are also overridden in each copy: `nts`, `start_year`, `output_dt`, `n_iter` (= `replicates`), seed, and no diagnostics or checkpoints. With `nts_schedule` (e.g. `2920;4380;5840`: 1-year spin-up plus 1, 2 and 3 years), early generations use shorter runs as a pre-calibration and later generations use the full length. Each time the run length changes, the tolerance is re-anchored to the new distance scale. Use the base scenario's `spinup` to discard a burn-in before outputs are compared.

## Inputs

A calibration folder holds `calibration.csv`, `parameters.csv`, `targets.csv` and one data file per target.

### `calibration.csv` (key,value)

| Key | Default | Meaning |
|---|---|---|
| `scenario` | — | The base scenario's `files.csv` (repository-relative or relative to this folder) |
| `parameters`, `targets` | `parameters.csv`, `targets.csv` | Parameter and target tables |
| `output_dir` | `results` | Where everything is written |
| `n_particles` | 64 | Particles per generation |
| `n_generations` | 6 | Maximum SMC generations after the prior |
| `alpha` | 0.5 | Quantile of the previous distances used as the next tolerance |
| `min_acceptance` | 0.02 | Stop when the acceptance rate falls below this |
| `epsilon_target` | 0 | Stop when ε reaches this value |
| `max_simulations` | 100000 | Hard limit on model runs |
| `replicates` | 1 | Stochastic replicates per candidate (`n_iter`); summaries pool replicates |
| `nts_schedule` | 0 | Time steps per generation, separated by `;` (the last value repeats; 0 = scenario value) |
| `start_year`, `output_dt` | scenario | Run-control overrides |
| `backend` | `local` | `serial`, `local` (Julia Distributed workers) or `slurm` |
| `workers` | 4 | Local worker processes, or maximum concurrent SLURM array tasks |
| `threads` | 1 | Julia threads per worker |
| `gpus` | — | GPU ids to assign round-robin to local workers (`0;1;2;3`); each worker sees only its own GPU |
| `slurm_template`, `slurm_poll_seconds` | `slurm_template.sh`, 60 | SLURM array script and polling interval |
| `emulator`, `emulator_pmin`, `emulator_max_points` | 1, 0.05, 600 | GP screening |
| `keep_outputs` | 0 | Keep every run's `results/` (disk-hungry); 0 keeps only distances |
| `seed` | 1 | Master seed: run *n* uses `seed + n` |

### `parameters.csv`

| Column | Meaning |
|---|---|
| `address` | `file:selector:column`. `file` is a `files.csv` key (`focal_trait`, `resource_trait`, `fisheries`, `params`, `envi_pref`, `benthic_pref`, `reproduction`, `recruitment_env`, …) or an alias (`traits`, `resource`, `fishery`, `recruitment`). `selector` is a value of the file's first column (a species or fishery name), or `Column=Value` pairs joined by `&`, or `*` for every row. For `params`, the selector is the parameter `Name`. `column` is the column to overwrite. |
| `name` | Short label used in outputs (defaults to the address) |
| `prior`, `p1`, `p2` | `uniform(a,b)`, `loguniform(a,b)`, `normal(μ,σ)`, `lognormal(μlog,σlog)`, `beta(α,β)`, `gamma(k,θ)` |
| `lower`, `upper` | Optional truncation bounds |
| `log_scale` | 1 = perturb on the log scale (recommended for positive, multiplicative parameters) |

Examples: `traits:Red Snapper:M`, `fishery:Comm_IFQ_VerticalLine:L50`, `benthic_pref:species=Red Snapper&structure_type=platform:attraction`, `params:num_foraging_attempts:Value`.

### `targets.csv`

| Column | Meaning |
|---|---|
| `name` | Label |
| `type` | One of the target types below |
| `species` / `fishery` | Focal species name, or fishery name(s) separated by `;` (landings and discards) |
| `data` | CSV with the observations (path relative to the calibration folder) |
| `weight` | Relative weight in the overall distance |
| `options` | `key=value;key=value` (below) |
| `enabled` | 0 to switch a target off without deleting it |

### Target types

Each target returns a per-observation discrepancy *D*: the mean squared standardised residual for continuous data, or the deviance per category for proportions. The ABC distance is the weight-averaged *D* over targets, so targets with different numbers of observations are comparable. An observation that the model cannot produce (no agents in that year or bin, or a failed run) counts as a 5-sd miss.

| Type | Data columns | Model quantity |
|---|---|---|
| `length_at_age` | `age, mean_length[, sd]` (years, mm) | Abundance-weighted mean length by integer age |
| `maturity` | `length_lower, length_upper, prop_mature[, n]` | Proportion mature by length bin (binomial deviance) |
| `weight_length` | `length, weight[, cv]` | Mean agent weight by length |
| `max_age` | `value[, sd]` | 99th percentile of agent age |
| `natural_mortality` | `value[, sd]` | Mean annual starvation + predation + other mortality (`MortalityTimeSeries`) |
| `index` | `year, value[, cv]` | Annual mean abundance or biomass, with optional survey selectivity and area/depth/month filters. Lognormal error; catchability *q* is estimated analytically unless `catchability=<value>` |
| `landings`, `discards` | `year, value[, cv]` | Annual tonnage (landings) or dead discards for the named fishery or fisheries. Lognormal error |
| `length_comp`, `age_comp` | `[year,] bin_lower, bin_upper, value` | Composition, with optional selectivity (multinomial deviance with effective sample size `n_eff`) |
| `center_of_gravity` | `year, lon, lat[, sd_km]` | Abundance-weighted centroid (distance in km) |
| `depth_use` | `depth_lower, depth_upper, value` or `mean_depth[, sd]` | Depth distribution or mean depth |
| `habitat_use` | `[year,] value[, sd]` | Mean structure association (0–1) |
| `occupancy` | `lon, lat, present[, year]` | Presence within `radius_km` of each station (binomial deviance) |
| `diet` | `prey, value` | Diet proportions by prey name, from the `Diet` array of `Population_Results_*.h5` |

**Options:** `years=2015-2020`, `months=9;10;11`, `metric=abundance|biomass`, `length_min`/`length_max`, `lon_min`/`lon_max`/`lat_min`/`lat_max`, `depth_min`/`depth_max`, `sel_l50`/`sel_slope` (logistic selectivity), `catchability`, `cv`, `sd`, `n_eff`, `radius_km`.

## Running in parallel

* **`local`**: Julia `Distributed` worker processes are started automatically with `--project` and `-t threads`. With `gpus`, each worker gets its own `CUDA_VISIBLE_DEVICES`, so four GPUs can run four candidates at once. Every worker picks GPU or CPU automatically, as in a normal run.
* **`slurm`**: Each batch of candidates is submitted as a SLURM job array (`sbatch --parsable`). Each task runs `SwimmingIndividuals.Calibration.evaluate_run(config, run_dir)`. The controller polls for `distance.txt` and treats tasks that end without a result as failed runs. Copy `slurm_template.sh` and add your partition, account, GPU and module lines. The placeholders `{{NJOBS}} {{MAXPAR}} {{THREADS}} {{LOGDIR}} {{JOBLIST}} {{ROOT}} {{CONFIG}}` are filled in for you. Run the controller itself on a login or interactive node, or as a small long-running job.
* **`serial`**: Runs one candidate at a time, for debugging.

## Outputs (`output_dir`)

| File | Content |
|---|---|
| `simulations.csv` | Every simulation: generation, run length, parameters, distance, per-target discrepancies (`D_<target>`) |
| `particles_gen<k>.csv` | Accepted particles, weights, distances and tolerance for each generation |
| `posterior_summary.csv` | Weighted mean, sd, median, 95% interval, minimum-distance value and prior mean per parameter |
| `tolerances.csv` | ε by generation |
| `best_fit/median`, `best_fit/best` | Runnable scenarios with the posterior medians or the minimum-distance particle (`julia run_scenario.jl <dir>`) |
| `plots/` | `posterior_marginals.png` (posterior vs prior), `posterior_pairs.png`, `tolerances.png`, `distance_vs_parameter.png`, `fits.png` (observed vs model for time-series and growth targets, from a full posterior-median run) |
| `runs/` | Per-candidate folders (`theta.csv`, `discrepancy.csv`, `distance.txt`, `error.txt` if the run failed) |

## Practical advice

* **Start with `--check`.** It runs the prior means once and lists each target's discrepancy, which catches mismatched names, empty filters and units before you spend compute.
* **Calibrate a few parameters at a time.** Choose 3–8 parameters with real uncertainty that the targets can inform, such as background *M*, recruitment or hatch survival, a bioenergetic multiplier, selectivity, or habitat attraction. Fix the rest from the literature.
* **Use targets that inform the parameters.** Each parameter should be informed by at least one target: growth informs bioenergetics, the index and landings inform recruitment and *M*, and habitat use informs attraction. `distance_vs_parameter.png` shows which parameters are actually constrained.
* **Run a twin experiment first.** Generate synthetic targets from known parameter values and check that the calibration recovers them (`julia --project examples/SEDAR/make_synthetic_targets.jl <calibration.csv> --enable` writes synthetic index, landings and length-composition targets for any SEDAR stock).
* **Budget compute.** A budget of 48 particles × 6 generations with emulator screening typically needs 400–1,000 runs. Short pre-calibration runs (`nts_schedule`) and 1-year spin-ups make each run much cheaper.
* **Stochasticity.** With `replicates > 1`, each candidate's summaries pool several stochastic replicates. This reduces noise in the distance, at proportional cost.

## References

* Beaumont, M.A., Cornuet, J.-M., Marin, J.-M., Robert, C.P. (2009). Adaptive approximate Bayesian computation. *Biometrika* 96: 983–990.
* Toni, T., Welch, D., Strelkowa, N., Ipsen, A., Stumpf, M.P.H. (2009). Approximate Bayesian computation scheme for parameter inference and model selection in dynamical systems. *J. R. Soc. Interface* 6: 187–202.
* Wilkinson, R. (2014). Accelerating ABC methods using Gaussian processes. *AISTATS*, PMLR 33: 1015–1023.
* van der Vaart, E., Beaumont, M.A., Johnston, A.S.A., Sibly, R.M. (2015). Calibration and evaluation of individual-based models using Approximate Bayesian Computation. *Ecological Modelling* 312: 182–190.
* Grimm, V., Railsback, S.F. (2012). Pattern-oriented modelling: a "multi-scope" for predictive systems ecology. *Phil. Trans. R. Soc. B* 367: 273–280.
