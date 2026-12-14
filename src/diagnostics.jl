# ===================================================================
# Mortality budget diagnostic (params.csv: mortality_budget,1)
# ===================================================================
# Attributes every change in each species' abundance to the process that caused
# it, by comparing the agents before and after each process call in TimeStep!:
#
#   natural_M     instantaneous natural mortality (trait M)
#   starvation    schools whose energy reserve fell below zero
#   max_age       schools that reached Max_Age
#   pred_agents   eaten by other agents (behavior / foraging)
#   pred_resource eaten by resource groups
#   fishing       landed + discarded mortality
#   births        recruits added by reproduction
#
# Counts are split into larvae (age < Larval_Duration) and post-larval fish.
# Totals accumulate over `mortality_budget` days (1 = daily) and are appended to
# <res_dir>/MortalityBudget.csv. Off by default; costs one host copy of
# (alive, abundance, unique_id, age) per process call when on.
# ===================================================================

const BUDGET_CAUSES = (:natural_M, :starvation, :max_age, :pred_agents, :pred_resource, :fishing, :births)

mutable struct MortalityBudget
    larva::Matrix{Float64}   # species x cause
    post::Matrix{Float64}
    biomass::Matrix{Float64} # species x cause (g, all stages)
end
const MORT_BUDGET = Ref{Union{Nothing,MortalityBudget}}(nothing)
const BUDGET_EVERY_DAYS = Ref{Int}(1)

budget_on() = MORT_BUDGET[] !== nothing

# --- Residual natural mortality (params.csv natural_mortality,residual) -------------
# Trait M is the TOTAL natural mortality of an assessment, which already contains
# predation. In residual mode the instantaneous M applied each step is reduced by the
# natural mortality the model simulates explicitly (predation by agents and resource
# groups, starvation, max age) of post-larval fish, averaged over the last
# `residual_m_window_days` (default 30): M_applied = max(floor·M, M − Z_explicit).
const RESIDUAL_M = Ref{Bool}(false)
const RESIDUAL_M_FLOOR = Ref{Float64}(0.0)
const RESIDUAL_M_WINDOW = Ref{Float64}(30.0)
const EXPLICIT_DEATHS = Ref{Vector{Float64}}(Float64[])   # EWMA of explicit deaths per step
const EXPLICIT_N = Ref{Vector{Float64}}(Float64[])        # EWMA of post-larval abundance
const EXPLICIT_STEP_DEATHS = Ref{Vector{Float64}}(Float64[])

function init_residual_m!(nsp::Integer, on::Bool, floor_frac::Real, window_days::Real)
    RESIDUAL_M[] = on; RESIDUAL_M_FLOOR[] = floor_frac; RESIDUAL_M_WINDOW[] = window_days
    EXPLICIT_DEATHS[] = zeros(nsp); EXPLICIT_N[] = zeros(nsp); EXPLICIT_STEP_DEATHS[] = zeros(nsp)
end

tracking_on() = budget_on() || RESIDUAL_M[]

"Folds this step's explicit deaths of species `sp` into the running averages."
function update_explicit_mortality!(model, sp::Int)
    RESIDUAL_M[] || return
    d = model.individuals.animals[sp].data
    alive = host_array(d.alive); age = host_array(d.age); ab = host_array(d.abundance)   # read-only
    lv = Float32(model.individuals.animals[sp].p.Larval_Duration[2][sp])
    n = sum(Float64(ab[i]) for i in eachindex(alive) if alive[i] == 1.0f0 && age[i] >= lv; init=0.0)
    w = clamp(model.dt / (RESIDUAL_M_WINDOW[] * 1440.0), 0.0, 1.0)
    # The first step seeds the averages directly instead of blending with zero.
    first = EXPLICIT_N[][sp] == 0.0
    EXPLICIT_DEATHS[][sp] = first ? EXPLICIT_STEP_DEATHS[][sp] : (1 - w) * EXPLICIT_DEATHS[][sp] + w * EXPLICIT_STEP_DEATHS[][sp]
    EXPLICIT_N[][sp] = first ? n : (1 - w) * EXPLICIT_N[][sp] + w * n
    EXPLICIT_STEP_DEATHS[][sp] = 0.0
end

"Annual natural mortality to apply to species `sp` (total M, or the residual)."
function applied_m(model, sp::Int, m_annual::Real)
    RESIDUAL_M[] || return Float64(m_annual)
    n = EXPLICIT_N[][sp]
    n > 0 || return Float64(m_annual)
    z_step = clamp(EXPLICIT_DEATHS[][sp] / n, 0.0, 0.999)
    z_annual = -log(1 - z_step) * (365.0 * 1440.0 / model.dt)
    return max(RESIDUAL_M_FLOOR[] * m_annual, m_annual - z_annual)
end

# Per-slot attribution loop of budget_record! (function barrier: concrete types).
function _budget_loop!(B::MortalityBudget, on::Bool, before, after, sp::Int, cause::Symbol,
                       residual::Bool, step_deaths::Vector{Float64})
    ci(c) = findfirst(==(c), BUDGET_CAUSES)
    n = min(length(before.alive), length(after.alive))
    for i in 1:length(after.alive)
        if i <= n && before.alive[i] == 1.0f0
            same = after.alive[i] == 1.0f0 && after.uid[i] == before.uid[i]
            lost = same ? max(0, before.ab[i] - after.ab[i]) : before.ab[i]
            if lost > 0
                c = cause
                if cause === :energy
                    c = before.age[i] / 365f0 >= before.max_age - 1f-3 ? :max_age : :starvation
                end
                if on
                    k = ci(c)
                    (before.age[i] < before.larval ? B.larva : B.post)[sp, k] += lost
                    B.biomass[sp, k] += lost * before.bind[i]
                end
                if residual && before.age[i] >= before.larval && c in (:starvation, :max_age, :pred_agents, :pred_resource)
                    step_deaths[sp] += lost
                end
            end
            if on && !same && after.alive[i] == 1.0f0 && cause === :energy   # slot reused by a recruit
                B.larva[sp, ci(:births)] += after.ab[i]; B.biomass[sp, ci(:births)] += after.ab[i] * after.bind[i]
            end
        elseif on && after.alive[i] == 1.0f0 && cause === :energy        # new slot filled by a recruit
            B.larva[sp, ci(:births)] += after.ab[i]; B.biomass[sp, ci(:births)] += after.ab[i] * after.bind[i]
        end
    end
    return nothing
end

function init_mortality_budget!(nsp::Integer)
    n = length(BUDGET_CAUSES)
    MORT_BUDGET[] = MortalityBudget(zeros(nsp, n), zeros(nsp, n), zeros(nsp, n))
end

"Host snapshot of the fields needed to attribute abundance changes."
function budget_snapshot(model, sp::Int)
    d = model.individuals.animals[sp].data
    (alive = Array(d.alive), ab = Array(d.abundance), uid = Array(d.unique_id),
     age = Array(d.age), bind = Array(d.biomass_ind), larval = Float32(model.individuals.animals[sp].p.Larval_Duration[2][sp]),
     max_age = Float32(trait_value(model.individuals.animals[sp].p, :Max_Age, sp, 25.0)))
end

"""
    budget_record!(model, sp, before, cause)

Attributes the abundance lost since `before` to `cause`. For `:energy`, losses
are split into starvation / max_age (by the agent's age) and gains into births.
"""
function budget_record!(model, sp::Int, before, cause::Symbol)
    tracking_on() || return
    B = budget_on() ? MORT_BUDGET[] : MortalityBudget(zeros(1, 1), zeros(1, 1), zeros(1, 1))
    on = budget_on()
    after = budget_snapshot(model, sp)
    _budget_loop!(B, on, before, after, sp, cause, RESIDUAL_M[], EXPLICIT_STEP_DEATHS[])
    return nothing
end

"Appends the accumulated budget (and current stock) to <res_dir>/MortalityBudget.csv and resets it."
function write_mortality_budget!(sim, date)
    budget_on() || return
    B = MORT_BUDGET[]; model = sim.model
    files = model.files
    res_dir = files[files.File .== "res_dir", :Destination][1]
    mkpath(res_dir)
    path = joinpath(res_dir, "MortalityBudget.csv")
    new = !isfile(path)
    open(path, "a") do io
        new && println(io, "run,date,species,stage,abundance,biomass_t," * join(string.(BUDGET_CAUSES), ","))
        for sp in 1:size(B.post, 1)
            d = model.individuals.animals[sp].data
            alive = Array(d.alive) .== 1.0f0
            age = Array(d.age); ab = Array(d.abundance); bs = Array(d.biomass_school)
            lv = Float32(model.individuals.animals[sp].p.Larval_Duration[2][sp])
            for (stage, M, mask) in (("larva", B.larva, alive .& (age .< lv)), ("postlarval", B.post, alive .& (age .>= lv)))
                println(io, join((sim.run, date, sp, stage, sum(ab[mask]; init=0), round(sum(bs[mask]; init=0.0) / 1e6; digits=3),
                                  (round(M[sp, k]; digits=1) for k in eachindex(BUDGET_CAUSES))...), ","))
            end
            println(io, join((sim.run, date, sp, "biomass_t", "", "", (round(B.biomass[sp, k] / 1e6; digits=3) for k in eachindex(BUDGET_CAUSES))...), ","))
        end
    end
    B.larva .= 0; B.post .= 0; B.biomass .= 0
    return nothing
end
