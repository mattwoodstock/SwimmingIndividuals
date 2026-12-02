# ===================================================================
# Compare the Red Snapper habitat-change scenarios
# ===================================================================
#   julia --project compare_scenarios.jl            (from examples/RedSnapper)
#
# Reads results/<scenario>/Individual/IndividualResults_1_*.csv and
# results/<scenario>/Structures/structure_timeline.csv for the baseline,
# decommissioning-with-removal and decommissioning-with-reefing runs, and writes
#   results/scenario_comparison.csv   (biomass, structure association, residence)
#   results/scenario_comparison.png
# ===================================================================
using CSV, DataFrames, Plots, Statistics, Dates

const SCENARIOS = ["baseline", "decom_removal", "decom_reefing"]
const ROOT = joinpath(@__DIR__, "results")

function summarise(scen)
    dir = joinpath(ROOT, scen, "Individual")
    isdir(dir) || return nothing
    rows = DataFrame(scenario=String[], step=Int[], biomass_t=Float64[], abundance=Float64[],
                     assoc_mean=Float64[], adult_assoc=Float64[], residence_days=Float64[], mean_Re=Float64[])
    for f in readdir(dir)
        m = match(r"IndividualResults_1_(\d+)\.csv", f)
        m === nothing && continue
        df = CSV.read(joinpath(dir, f), DataFrame)
        nrow(df) == 0 && continue
        w = Float64.(df.Abundance)
        adult = df.Length .>= 300
        push!(rows, (scen, parse(Int, m.captures[1]), sum(df.Biomass) / 1e6, sum(w),
                     sum(df.StructureAssoc .* w) / sum(w),
                     any(adult) ? sum(df.StructureAssoc[adult] .* w[adult]) / sum(w[adult]) : NaN,
                     sum(df.ResidenceDays .* w) / sum(w), median(df.Reynolds)))
    end
    sort!(rows, :step)
end

parts = filter(!isnothing, summarise.(SCENARIOS))
res = isempty(parts) ? DataFrame() : vcat(parts...)
if nrow(res) == 0
    @warn "No results found under $ROOT. Run the scenarios first, e.g.\n  julia run_scenario.jl examples/RedSnapper\n  julia run_scenario.jl examples/RedSnapper files_decom_removal.csv\n  julia run_scenario.jl examples/RedSnapper files_decom_reefing.csv"
else
    CSV.write(joinpath(ROOT, "scenario_comparison.csv"), res)
    p1 = plot(title="Red snapper biomass (t)", xlabel="model step", legend=:bottomleft)
    p2 = plot(title="Adults associated with structure", xlabel="model step", ylims=(0, 1), legend=false)
    for s in SCENARIOS
        d = res[res.scenario .== s, :]
        nrow(d) == 0 && continue
        plot!(p1, d.step, d.biomass_t, label=s, lw=2)
        plot!(p2, d.step, d.adult_assoc, label=s, lw=2)
    end
    tl = DataFrame()
    for s in SCENARIOS
        f = joinpath(ROOT, s, "Structures", "structure_timeline.csv")
        isfile(f) || continue
        d = CSV.read(f, DataFrame); d.scenario .= s; append!(tl, d)
    end
    p3 = plot(title="Active platforms", xlabel="date", legend=false)
    if nrow(tl) > 0
        for s in SCENARIOS
            d = tl[(tl.scenario .== s) .& (tl.type .== "platform"), :]
            nrow(d) == 0 || plot!(p3, Date.(d.date), d.n_features_active, lw=2, seriestype=:steppost)
        end
    end
    savefig(plot(p1, p2, p3, layout=(3, 1), size=(800, 900)), joinpath(ROOT, "scenario_comparison.png"))
    @info "Wrote $(joinpath(ROOT, "scenario_comparison.csv")) and scenario_comparison.png"
end
