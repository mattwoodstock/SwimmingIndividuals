# ===================================================================
# Twin experiment: SYNTHETIC time-series targets for any SEDAR stock example
# ===================================================================
# Real survey indices, landings and length compositions come from the SEDAR
# assessment data. Until you add them, this script runs a stock's scenario once at
# known "true" parameter values (the prior medians in parameters.csv), adds
# observation noise, and writes the files that the stock's disabled time-series
# targets point at:
#
#   calibration/data/index.csv        survey index (abundance above sel_l50, CV 0.25)
#   calibration/data/landings.csv     landings of the target's fleets (t per year, CV 0.1)
#   calibration/data/length_comp.csv  catch length composition (multinomial, n = 100 per year)
#
# Calibrating against them checks that the calibration recovers the true values
# (parameter identifiability). From the repository root:
#
#   julia --project examples/SEDAR/make_synthetic_targets.jl examples/SEDAR/GulfOfMexico/RedSnapper/calibration/calibration.csv [--enable]
#
# --enable switches those three targets on in targets.csv. The true values are
# printed and saved to data/synthetic_truth.csv.
# ===================================================================
using SwimmingIndividuals
using SwimmingIndividuals.Calibration: load_config, materialize, load_outputs, CalTarget, _agents
using CSV, DataFrames, Random, Dates, Statistics
import Distributions

cfgpath = first(filter(a -> !startswith(a, "--"), ARGS))
here = dirname(abspath(cfgpath))
cfg = load_config(cfgpath)
θ_true = [Distributions.quantile(p.prior, 0.5) for p in cfg.parameters]
rng = MersenneTwister(2024)
targets = CSV.read(joinpath(here, "targets.csv"), DataFrame; stringtype=String)
row(type) = (k = findfirst(==(type), targets.type); k === nothing ? nothing : targets[k, :])
opts(r) = r === nothing || ismissing(r.options) ? Dict{String,String}() :
          Dict(String(strip(a)) => String(strip(b)) for (a, b) in (split(kv, '=') for kv in split(r.options, ';') if occursin('=', kv)))
species = coalesce(targets.species[findfirst(!ismissing, targets.species)], "")

files = materialize(cfg, θ_true, joinpath(cfg.output_dir, "runs", "truth"); nts=maximum(cfg.nts_schedule), seed=7)
setup_and_run_model(files)
o = load_outputs(files)
data = joinpath(here, "data"); mkpath(data)
noise(x, cv) = x * exp(cv * randn(rng) - cv^2 / 2)
tgt(type, op) = CalTarget("tmp", type, species, "", DataFrame(), 1.0, op)

# survey index: abundance of fish above the survey selectivity, CV 0.25
op = opts(row("index")); get!(op, "sel_l50", "200")
s, w = _agents(o, tgt("index", op))
yrs = sort(unique(year.(s.date)))
idx = [sum(w[year.(s.date) .== y]) / length(unique(zip(s.run[year.(s.date) .== y], s.ts[year.(s.date) .== y]))) for y in yrs]
CSV.write(joinpath(data, "index.csv"), DataFrame(year=yrs, value=noise.(idx ./ mean(idx), 0.25), cv=0.25))

# landings of the target's fleets (cumulative tonnage per year), CV 0.1
r = row("landings")
if r !== nothing && !ismissing(r.fishery) && nrow(o.fish) > 0
    f = o.fish[in.(o.fish.Name, Ref(split(r.fishery, ';'))), :]
    fy = sort(unique(year.(f.date)))
    land = [sum(maximum(g.Tonnage) for g in groupby(f[year.(f.date) .== y, :], :Name)) for y in fy]
    CSV.write(joinpath(data, "landings.csv"), DataFrame(year=fy, value=noise.(land, 0.1), cv=0.1))
end

# catch length composition (fishery selectivity), multinomial n = 100 per year
op = opts(row("length_comp"))
s, w = _agents(o, tgt("length_comp", op))
lmax = isempty(s.Length) ? 1000.0 : maximum(s.Length)
bw = max(10.0, round(lmax / 15 / 10) * 10); edges = collect(0:bw:(lmax + bw))
rows = DataFrame(year=Int[], bin_lower=Float64[], bin_upper=Float64[], value=Float64[])
for y in yrs
    k = year.(s.date) .== y; any(k) || continue
    p = [sum(w[k .& (s.Length .>= lo) .& (s.Length .< lo + bw)]) for lo in edges[1:end-1]]
    sum(p) > 0 || continue
    p ./= sum(p); counts = zeros(length(p))
    for _ in 1:100; counts[findfirst(>=(rand(rng)), cumsum(p))] += 1; end
    for (lo, c) in zip(edges[1:end-1], counts); push!(rows, (y, lo, lo + bw, c)); end
end
CSV.write(joinpath(data, "length_comp.csv"), rows)

CSV.write(joinpath(data, "synthetic_truth.csv"), DataFrame(name=[p.name for p in cfg.parameters], value=θ_true))
if "--enable" in ARGS
    targets.enabled = [t in ("index", "landings", "length_comp") ? 1 : e for (t, e) in zip(targets.type, targets.enabled)]
    CSV.write(joinpath(here, "targets.csv"), targets)
end
println("Synthetic targets written to $data (true θ = $θ_true)")
