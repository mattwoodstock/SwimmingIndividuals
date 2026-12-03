# ===================================================================
# ABC-SMC (adaptive tolerances; Beaumont et al. 2009, Del Moral et al. 2012)
# ===================================================================
#
# Generation 0: N particles from the prior (all simulated, all kept).
# Generation g: tolerance ε_g = alpha-quantile of the previous generation's
#   distances. Proposals: draw a particle by weight, perturb it with a Gaussian
#   kernel (2 x weighted covariance, on the log scale for log_scale parameters),
#   reject outside the prior support, optionally screen with the GP emulator,
#   simulate in parallel batches, accept if distance <= ε_g, until N accepted.
#   Weights: w_i ∝ π(θ_i) / Σ_j w_j K(θ_i | θ_j).
# Stops at n_generations, when ε <= epsilon_target, or when the acceptance
# rate falls below min_acceptance.
#
# Short runs (`nts_schedule`): a different run length per generation. When the
# length changes, the tolerance is re-anchored to the new distance scale using
# the first batch of proposals (a pre-calibration phase).
# ===================================================================

_to_phi(p::CalParameter, v) = p.log_scale ? log(v) : v
_from_phi(p::CalParameter, φ) = p.log_scale ? exp(φ) : φ
_in_support(p::CalParameter, v) = isfinite(v) && p.lower <= v <= p.upper && pdf(p.prior, v) > 0
"Prior density in the perturbation (φ) space (Jacobian for log-scale parameters)."
_prior_phi(ps, θ) = prod(pdf(p.prior, v) * (p.log_scale ? v : 1.0) for (p, v) in zip(ps, θ))
_unit(ps, θ) = [clamp(cdf(p.prior, v), 1e-6, 1 - 1e-6) for (p, v) in zip(ps, θ)]

function _weighted_cov(Φ::Matrix{Float64}, w::Vector{Float64})
    μ = vec(sum(Φ .* w, dims=1)) ./ sum(w)
    C = zeros(size(Φ, 2), size(Φ, 2))
    for i in 1:size(Φ, 1)
        r = Φ[i, :] .- μ; C .+= w[i] .* (r * r')
    end
    C ./= sum(w)
    C + 1e-10 * I
end

"""
    calibrate(config_path) -> (particles::DataFrame, summary::DataFrame)
"""
function calibrate(config_path::AbstractString)
    config_path = abspath(config_path)
    cfg = _cached_config(config_path)
    rng = MersenneTwister(cfg.seed)
    out = cfg.output_dir; mkpath(out)
    ps = cfg.parameters; d = length(ps); N = cfg.n_particles
    pnames = [p.name for p in ps]; tnames = [t.name for t in cfg.targets]
    @info "ABC-SMC: $(d) parameter(s), $(length(cfg.targets)) target(s), $(N) particles, backend=$(cfg.backend)"

    sims = DataFrame(); nsim = Ref(0)
    batchsize = max(cfg.backend == "serial" ? 1 : cfg.workers, 1) * (cfg.backend == "slurm" ? 8 : 2)

    function simulate(Θ::Vector{Vector{Float64}}, gen::Int, nts::Int)
        dirs = String[]
        for θ in Θ
            nsim[] += 1
            rd = joinpath(out, "runs", "g$(gen)", "sim$(nsim[])")
            materialize(cfg, θ, rd; nts=nts, seed=cfg.seed + nsim[])
            CSV.write(joinpath(rd, "theta.csv"), DataFrame(parameter=pnames, value=θ))
            push!(dirs, rd)
        end
        dist = run_batch(cfg, config_path, dirs)
        for (θ, rd, dd) in zip(Θ, dirs, dist)
            _, D = read_result(rd, length(tnames))
            row = Dict{Symbol,Any}(:generation => gen, :sim => parse(Int, replace(basename(rd), "sim" => "")), :distance => dd, :nts => nts, :run_dir => rd)
            for (k, n) in enumerate(pnames); row[Symbol(n)] = θ[k]; end
            for (k, n) in enumerate(tnames); row[Symbol("D_" * n)] = D[k]; end
            push!(sims, row; cols=:union)
        end
        CSV.write(joinpath(out, "simulations.csv"), sims)
        return dist
    end

    nts_for(g) = cfg.nts_schedule[min(g + 1, length(cfg.nts_schedule))]

    # ---------------- generation 0: prior
    Θ = [[rand(rng, p.prior) for p in ps] for _ in 1:N]
    dist = simulate(Θ, 0, nts_for(0))
    pop = (θ = Θ, w = fill(1.0 / N, N), d = dist)
    _write_particles(out, 0, pop, ps, Inf)
    eps_hist = Float64[Inf]; gp = nothing

    for g in 1:cfg.n_generations
        ε = quantile(filter(isfinite, pop.d), cfg.alpha)
        re_anchor = nts_for(g) != nts_for(g - 1)
        Φprev = reduce(vcat, [permutedims([_to_phi(p, v) for (p, v) in zip(ps, θ)]) for θ in pop.θ])
        Σ = 2 .* _weighted_cov(Φprev, pop.w)
        K = MvNormal(zeros(d), Symmetric(Σ))
        if cfg.emulator
            ok = isfinite.(sims.distance) .& (sims.distance .> 0) .& (sims.nts .== nts_for(g))  # same run length only
            sub = sims[ok, :]
            nrow(sub) > cfg.emulator_max_points && (sub = sub[sortperm(sub.distance)[1:cfg.emulator_max_points], :])
            if nrow(sub) >= max(10, 2d)
                X = reduce(vcat, [permutedims(_unit(ps, [r[Symbol(n)] for n in pnames])) for r in eachrow(sub)])
                gp = try fit_emulator(X, log.(sub.distance)) catch err
                    @warn "Emulator fit failed ($err); continuing without screening"; nothing
                end
            end
        end
        acc_θ = Vector{Vector{Float64}}(); acc_d = Float64[]; tried = 0
        while length(acc_θ) < N && nsim[] < cfg.max_simulations
            cand = Vector{Vector{Float64}}(); attempts = 0
            while length(cand) < batchsize && attempts < 1000 * batchsize
                attempts += 1
                j = rand(rng, Categorical(pop.w ./ sum(pop.w)))
                φ = Φprev[j, :] .+ rand(rng, K)
                θ = [_from_phi(p, x) for (p, x) in zip(ps, φ)]
                all(_in_support(p, v) for (p, v) in zip(ps, θ)) || continue
                if gp !== nothing && !re_anchor && p_accept(gp, _unit(ps, θ), ε) < cfg.emulator_pmin
                    continue
                end
                push!(cand, θ)
            end
            isempty(cand) && break
            dd = simulate(cand, g, nts_for(g))
            tried += length(cand)
            if re_anchor
                ε = quantile(filter(isfinite, dd), cfg.alpha); re_anchor = false
                @info "Run length changed: tolerance re-anchored to ε = $(round(ε, sigdigits=4))"
            end
            for (θ, x) in zip(cand, dd)
                x <= ε && (push!(acc_θ, θ); push!(acc_d, x))
            end
            @info @sprintf("gen %d: ε = %.4g, accepted %d/%d (simulated %d)", g, ε, length(acc_θ), N, tried)
        end
        isempty(acc_θ) && (@warn "No particles accepted in generation $g; stopping."; break)
        acc_θ = acc_θ[1:min(end, N)]; acc_d = acc_d[1:min(end, N)]
        # importance weights
        w = Float64[]
        for θ in acc_θ
            φ = [_to_phi(p, v) for (p, v) in zip(ps, θ)]
            den = sum(pop.w[j] * pdf(K, φ .- Φprev[j, :]) for j in eachindex(pop.w))
            push!(w, _prior_phi(ps, θ) / max(den, 1e-300))
        end
        w ./= sum(w)
        pop = (θ = acc_θ, w = w, d = acc_d)
        push!(eps_hist, ε)
        _write_particles(out, g, pop, ps, ε)
        rate = length(acc_θ) / max(tried, 1)
        @info @sprintf("generation %d done: ε = %.4g, acceptance %.3f, ESS %.1f", g, ε, rate, 1 / sum(w .^ 2))
        (ε <= cfg.epsilon_target || rate < cfg.min_acceptance) && break
    end

    summary = posterior_summary(pop, ps)
    CSV.write(joinpath(out, "posterior_summary.csv"), summary)
    CSV.write(joinpath(out, "tolerances.csv"), DataFrame(generation=0:length(eps_hist)-1, epsilon=eps_hist))
    write_best_fit(cfg, pop, ps, summary, joinpath(out, "best_fit"))
    try
        plot_calibration(cfg, config_path, pop, ps, eps_hist, sims, joinpath(out, "plots"))
    catch err
        @warn "Plotting failed: $err"
    end
    @info "Calibration finished. Results in $out"
    particles = DataFrame([Symbol(p.name) => [θ[k] for θ in pop.θ] for (k, p) in enumerate(ps)]...)
    particles.weight = pop.w; particles.distance = pop.d
    return particles, summary
end

function _write_particles(out, g, pop, ps, ε)
    df = DataFrame([Symbol(p.name) => [θ[k] for θ in pop.θ] for (k, p) in enumerate(ps)]...)
    df.weight = pop.w; df.distance = pop.d; df.epsilon = fill(ε, nrow(df))
    CSV.write(joinpath(out, "particles_gen$(g).csv"), df)
end

"""
    evaluate_parameters(config_path, θ; nts=0) -> (distance, per-target discrepancies)

Run one parameter set (e.g. a literature or assessment value) through the same
targets - useful to check a configuration before a full calibration.
"""
function evaluate_parameters(config_path::AbstractString, θ::AbstractVector; nts::Int=0, name="manual")
    cfg = _cached_config(abspath(config_path))
    rd = joinpath(cfg.output_dir, "runs", name)
    materialize(cfg, Float64.(θ), rd; nts=nts, seed=cfg.seed)
    d = evaluate_run(abspath(config_path), rd)
    return d, read_result(rd, length(cfg.targets))[2]
end
