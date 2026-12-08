# ===================================================================
# Calibration Script (ABC-SMC + Gaussian-process emulator)
# ===================================================================
# Usage from the repository root:
#   julia run_calibration.jl examples/SEDAR/GulfOfMexico/RedSnapper/calibration/calibration.csv
#   julia run_calibration.jl examples/SEDAR/GulfOfMexico/RedSnapper/calibration/calibration.csv --check
#
# --check runs one simulation at the prior means and prints each target's
# discrepancy, to validate a configuration before a full calibration.
# Parallel workers / SLURM are configured in calibration.csv (backend, workers).
# ===================================================================
using Pkg
Pkg.activate(@__DIR__)
# Dependencies are installed once with `julia setup.jl` (run here automatically only
# if the package cannot load).
try
    @eval using SwimmingIndividuals
catch err
    @info "Setting up the package environment (first run or changed dependencies)..." exception = err
    include(joinpath(@__DIR__, "setup.jl"))
    @eval using SwimmingIndividuals
end
using SwimmingIndividuals.Calibration: load_config
using Statistics

cfg_path = length(ARGS) >= 1 ? ARGS[1] : error("usage: julia run_calibration.jl <calibration.csv> [--check]")
if "--check" in ARGS
    cfg = load_config(cfg_path)
    θ = [mean(p.prior) for p in cfg.parameters]
    d, D = evaluate_parameters(cfg_path, θ; nts=cfg.nts_schedule[1], name="check")
    println("Distance at prior means: ", d)
    for (t, x) in zip(cfg.targets, D)
        println(rpad(t.name, 30), rpad(t.type, 20), round(x, sigdigits=4))
    end
else
    particles, summary = calibrate(cfg_path)
    show(stdout, MIME("text/plain"), summary); println()
end
