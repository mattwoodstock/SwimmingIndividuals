# ===================================================================
# Gaussian-process emulator of log(ABC distance)
# ===================================================================
#
# Inputs are parameters mapped to [0,1] (prior CDF); output is log(distance).
# Squared-exponential ARD kernel + nugget; hyperparameters maximise the log
# marginal likelihood (Nelder-Mead, Optim.jl). Used to screen ABC proposals: a
# candidate is only simulated when P(distance <= epsilon) under the emulator is
# at least `emulator_pmin` (Wilkinson 2014 "accelerating ABC using GPs";
# Järvenpää et al. 2018 style screening). Screening never changes the ABC
# acceptance rule itself - every accepted particle has a real simulated distance.
# ===================================================================

struct GPEmulator
    X::Matrix{Float64}          # n x d (unit cube)
    y_mean::Float64
    y_sd::Float64
    alpha::Vector{Float64}
    L::LowerTriangular{Float64,Matrix{Float64}}
    ls::Vector{Float64}         # length scales
    sf2::Float64                # signal variance
    sn2::Float64                # noise variance
end

_kern(a, b, ls, sf2) = sf2 * exp(-0.5 * sum(((a .- b) ./ ls) .^ 2))

function _K(X, ls, sf2)
    n = size(X, 1); K = Matrix{Float64}(undef, n, n)
    @inbounds for i in 1:n, j in i:n
        K[i, j] = K[j, i] = _kern(view(X, i, :), view(X, j, :), ls, sf2)
    end
    K
end

function _nlml(h, X, y)
    d = size(X, 2)
    ls = exp.(h[1:d]); sf2 = exp(h[d+1]); sn2 = exp(h[d+2]) + 1e-8
    K = _K(X, ls, sf2) + sn2 * I
    C = cholesky(Symmetric(K); check=false)
    issuccess(C) || return 1e10
    α = C \ y
    return 0.5 * dot(y, α) + sum(log.(diag(C.L))) + 0.5 * length(y) * log(2π)
end

"""
    fit_emulator(X, y) -> GPEmulator
X: n x d unit-cube inputs; y: log distances (finite).
"""
function fit_emulator(X::Matrix{Float64}, y::Vector{Float64})
    μ = mean(y); σ = std(y) > 0 ? std(y) : 1.0
    z = (y .- μ) ./ σ
    d = size(X, 2)
    h0 = vcat(fill(log(0.3), d), log(1.0), log(0.1))
    # derivative-free (robust across Optim versions; d + 2 hyperparameters)
    res = optimize(h -> _nlml(h, X, z), h0, NelderMead(), Optim.Options(iterations=1000))
    h = Optim.minimizer(res)
    ls = exp.(h[1:d]); sf2 = exp(h[d+1]); sn2 = exp(h[d+2]) + 1e-8
    C = cholesky(Symmetric(_K(X, ls, sf2) + sn2 * I))
    return GPEmulator(X, μ, σ, C \ z, C.L, ls, sf2, sn2)
end

"Predictive mean and sd of log(distance) at unit-cube point x."
function predict(gp::GPEmulator, x::AbstractVector)
    k = [_kern(view(gp.X, i, :), x, gp.ls, gp.sf2) for i in 1:size(gp.X, 1)]
    m = dot(k, gp.alpha)
    v = gp.L \ k
    var = max(gp.sf2 + gp.sn2 - dot(v, v), 1e-10)
    return gp.y_mean + gp.y_sd * m, gp.y_sd * sqrt(var)
end

"P(distance <= ε) under the emulator."
p_accept(gp::GPEmulator, x, ε) = (t = predict(gp, x); cdf(Normal(), (log(ε) - t[1]) / t[2]))
