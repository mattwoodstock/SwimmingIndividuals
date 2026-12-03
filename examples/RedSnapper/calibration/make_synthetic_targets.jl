# ===================================================================
# Twin experiment: build SYNTHETIC time-series targets from a model run
# ===================================================================
# Real Gulf red snapper survey indices, landings and length compositions should
# come from SEDAR / NOAA data products. Until you add them, this script runs the
# scenario once at known "true" parameter values, adds observation noise, and
# writes data/synthetic_*.csv. Calibrating against these files checks that the
# calibration recovers the true values (parameter identifiability).
#
#   julia --project examples/RedSnapper/calibration/make_synthetic_targets.jl
#
# Then set enabled=1 for the synthetic targets in targets.csv (the script does
# this for you with --enable).
# ===================================================================
using SwimmingIndividuals
using SwimmingIndividuals.Calibration: load_config, materialize, load_outputs, CalTarget, _agents
using CSV, DataFrames, Random, Dates, Statistics

here = @__DIR__
cfg = load_config(joinpath(here, "calibration.csv"))
# "True" values (order = parameters.csv): M, hatch survival, activity multiplier, comm. L50, platform attraction
θ_true = [0.094, 0.01, 1.5, 380.0, 150.0]
length(θ_true) == length(cfg.parameters) || error("θ_true must match parameters.csv")
rng = MersenneTwister(2024)
rd = joinpath(cfg.output_dir, "runs", "truth")
files = materialize(cfg, θ_true, rd; nts=4380, seed=7)
setup_and_run_model(files)
o = load_outputs(files)
data = joinpath(here, "data")
noise(x, cv) = x * exp(cv * randn(rng) - cv^2 / 2)
tgt(type, opts) = CalTarget("tmp", type, "Red Snapper", "", DataFrame(), 1.0, opts)

# survey index (abundance of fish > ~200 mm, logistic survey selectivity), CV 0.25
s, w = _agents(o, tgt("index", Dict("sel_l50" => "200", "sel_slope" => "0.05")))
yrs = sort(unique(year.(s.date)))
idx = [sum(w[year.(s.date) .== y]) / length(unique(zip(s.run[year.(s.date) .== y], s.ts[year.(s.date) .== y]))) for y in yrs]
CSV.write(joinpath(data, "synthetic_index.csv"), DataFrame(year=yrs, value=noise.(idx ./ mean(idx), 0.25), cv=0.25))

# commercial landings (t, cumulative per year), CV 0.1
f = o.fish[o.fish.Name .== "Comm_IFQ_VerticalLine", :]
fy = sort(unique(year.(f.date)))
land = [maximum(f.Tonnage[year.(f.date) .== y]) for y in fy]
CSV.write(joinpath(data, "synthetic_landings.csv"), DataFrame(year=fy, value=noise.(land, 0.1), cv=0.1))

# length composition of the catch (fishery selectivity), 50-mm bins, multinomial n = 100 per year
s, w = _agents(o, tgt("length_comp", Dict("sel_l50" => "330", "sel_slope" => "0.05")))
rows = DataFrame(year=Int[], bin_lower=Float64[], bin_upper=Float64[], value=Float64[])
for y in yrs
    k = year.(s.date) .== y; any(k) || continue
    edges = 200:50:900
    p = [sum(w[k .& (s.Length .>= lo) .& (s.Length .< lo + 50)]) for lo in edges[1:end-1]]
    sum(p) > 0 || continue
    p ./= sum(p); counts = zeros(length(p))
    for _ in 1:100; counts[findfirst(>=(rand(rng)), cumsum(p))] += 1; end
    for (lo, c) in zip(edges[1:end-1], counts); push!(rows, (y, lo, lo + 50, c)); end
end
CSV.write(joinpath(data, "synthetic_length_comp.csv"), rows)

# structure association of fish > 180 mm, sd 0.05
s, w = _agents(o, tgt("habitat_use", Dict("length_min" => "180")))
hu = [(k = year.(s.date) .== y; sum(w[k] .* s.StructureAssoc[k]) / sum(w[k])) for y in yrs]
CSV.write(joinpath(data, "synthetic_habitat_use.csv"), DataFrame(year=yrs, value=clamp.(hu .+ 0.03 .* randn(rng, length(hu)), 0, 1), sd=0.05))

if "--enable" in ARGS
    t = CSV.read(joinpath(here, "targets.csv"), DataFrame; stringtype=String)
    t.enabled = [occursin("synthetic_", d) ? 1 : e for (d, e) in zip(t.data, t.enabled)]
    CSV.write(joinpath(here, "targets.csv"), t)
end
println("Synthetic targets written to $data (true θ = $θ_true)")
