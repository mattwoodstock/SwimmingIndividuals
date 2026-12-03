"""
    SwimmingIndividuals.Calibration

Calibrate a SwimmingIndividuals scenario to field data with Approximate Bayesian
Computation - Sequential Monte Carlo (ABC-SMC), accelerated by a Gaussian-process
emulator of the distance.

    using SwimmingIndividuals
    SwimmingIndividuals.Calibration.calibrate("examples/SEDAR/GulfOfMexico/RedSnapper/calibration/calibration.csv")

Inputs (in a calibration folder):
  calibration.csv  settings (key,value)
  parameters.csv   parameters to estimate: address, prior, bounds
  targets.csv      field-data targets: type, species/fishery, data file, weight, error model
  data/*.csv       the field data (one file per target)

Outputs (in `output_dir`):
  particles_gen<k>.csv   accepted particles, weights, distances and per-target discrepancies
  simulations.csv        every simulation run (for the emulator / diagnostics)
  posterior_summary.csv  weighted mean, sd and quantiles per parameter
  best_fit/              files.csv + overridden inputs for the best and posterior-median sets
  plots/                 marginal posteriors, distance by generation, fits to the data

See docs/components/calibration.md for the method and every option.
"""
module Calibration

using CSV, DataFrames, Distributions, Statistics, Random, LinearAlgebra, Dates, Printf
using HDF5, Optim, Distributed, Plots
using ..SwimmingIndividuals: setup_and_run_model

include("config.jl")
include("scenario.jl")
include("summaries.jl")
include("emulator.jl")
include("backends.jl")
include("abc.jl")
include("report.jl")

export calibrate, evaluate_parameters, evaluate_run

end # module Calibration
