# ===================================================================
# Posterior summaries, best-fit scenario, diagnostic plots
# ===================================================================

function _wquantile(x::Vector{Float64}, w::Vector{Float64}, q::Real)
    o = sortperm(x); cw = cumsum(w[o]) ./ sum(w)
    x[o][min(searchsortedfirst(cw, q), length(x))]
end

"Weighted posterior mean, sd, median and 95% interval per parameter, plus the minimum-distance particle."
function posterior_summary(pop, ps)
    best = argmin(pop.d)
    rows = NamedTuple[]
    for (k, p) in enumerate(ps)
        x = [θ[k] for θ in pop.θ]; w = pop.w
        m = sum(w .* x) / sum(w)
        push!(rows, (parameter=p.name, file=p.file, selector=p.selector, column=p.column,
                     mean=m, sd=sqrt(max(sum(w .* (x .- m) .^ 2) / sum(w), 0.0)),
                     median=_wquantile(x, w, 0.5), q025=_wquantile(x, w, 0.025), q975=_wquantile(x, w, 0.975),
                     best=x[best], prior_mean=mean(p.prior)))
    end
    DataFrame(rows)
end

"""
Write a runnable scenario with the posterior medians applied (`best_fit/median`)
and with the minimum-distance particle (`best_fit/best`), run the median once
with full outputs kept, and return its directory.
"""
function write_best_fit(cfg::CalConfig, pop, ps, summary, dir)
    mkpath(dir)
    for (tag, θ) in (("median", Float64.(summary.median)), ("best", Float64.(summary.best)))
        rd = joinpath(dir, tag)
        materialize(cfg, θ, rd; nts=cfg.nts_schedule[end], seed=cfg.seed)
        CSV.write(joinpath(rd, "theta.csv"), DataFrame(parameter=[p.name for p in ps], value=θ))
    end
    open(joinpath(dir, "README.txt"), "w") do io
        println(io, "median/ : scenario with posterior medians; best/ : minimum-distance particle.")
        println(io, "Run either with: julia run_scenario.jl $(joinpath(dir, "median"))")
        println(io, "Each folder only contains the edited CSVs; everything else points at the base scenario.")
    end
    return joinpath(dir, "median")
end

"""
Diagnostic plots: marginal posteriors vs priors, tolerance schedule, distance
vs parameter (all simulations), and observed vs predicted for time-series and
length-at-age targets (from one full run of the posterior-median scenario).
"""
function plot_calibration(cfg::CalConfig, config_path, pop, ps, eps_hist, sims, dir)
    mkpath(dir)
    # marginals
    plts = []
    for (k, p) in enumerate(ps)
        x = [θ[k] for θ in pop.θ]
        lo, hi = isfinite(p.lower) ? p.lower : quantile(p.prior, 0.001), isfinite(p.upper) ? p.upper : quantile(p.prior, 0.999)
        g = range(lo, hi; length=200)
        pl = histogram(x; weights=pop.w, normalize=:pdf, bins=20, label="posterior", alpha=0.6, title=p.name, titlefontsize=8)
        plot!(pl, g, pdf.(p.prior, g); label="prior", lw=2, ls=:dash)
        push!(plts, pl)
    end
    savefig(plot(plts...; size=(350 * min(length(plts), 3), 280 * cld(length(plts), 3))), joinpath(dir, "posterior_marginals.png"))
    # pairwise (first 5 parameters)
    d = min(length(ps), 5)
    if d >= 2
        pp = []
        for i in 1:d, j in 1:d
            if i == j
                push!(pp, histogram([θ[i] for θ in pop.θ]; weights=pop.w, bins=15, legend=false, title=ps[i].name, titlefontsize=6))
            else
                push!(pp, scatter([θ[j] for θ in pop.θ], [θ[i] for θ in pop.θ]; ms=2, legend=false, alpha=0.6))
            end
        end
        savefig(plot(pp...; layout=(d, d), size=(220d, 220d)), joinpath(dir, "posterior_pairs.png"))
    end
    # tolerance schedule
    e = eps_hist[2:end]
    isempty(e) || savefig(plot(1:length(e), e; marker=:o, yscale=:log10, xlabel="generation", ylabel="ε", legend=false),
                          joinpath(dir, "tolerances.png"))
    # distance vs parameter
    ok = isfinite.(sims.distance)
    if any(ok)
        dp = [scatter(sims[ok, Symbol(p.name)], sims.distance[ok]; ms=2, marker_z=sims.generation[ok], yscale=:log10,
                      legend=false, xlabel=p.name, ylabel="distance", guidefontsize=7) for p in ps]
        savefig(plot(dp...; size=(350 * min(length(dp), 3), 280 * cld(length(dp), 3))), joinpath(dir, "distance_vs_parameter.png"))
    end
    # observed vs predicted from one full run of the median scenario
    rd = joinpath(cfg.output_dir, "best_fit", "median")
    @info "Running the posterior-median scenario once for fit plots"
    evaluate_run(config_path, rd; keep=true)
    o = load_outputs(joinpath(rd, "files.csv"))
    fits = []
    for t in cfg.targets
        pr = try predicted_series(o, t) catch; nothing end
        pr === nothing && continue
        x, y = pr
        obscol = t.type == "length_at_age" ? "mean_length" : "value"
        obs = _col(t.data, obscol, NaN)
        sc = t.type == "index" ? (s = filter(isfinite, obs ./ y); isempty(s) ? 1.0 : exp(mean(log.(s)))) : 1.0
        pl = scatter(x, obs; label="observed", title="$(t.name) ($(t.type))", titlefontsize=8)
        plot!(pl, x, y .* sc; label=t.type == "index" ? "model (scaled by q)" : "model", lw=2, marker=:x)
        push!(fits, pl)
    end
    isempty(fits) || savefig(plot(fits...; size=(420 * min(length(fits), 2), 300 * cld(length(fits), 2))),
                             joinpath(dir, "fits.png"))
    nothing
end
