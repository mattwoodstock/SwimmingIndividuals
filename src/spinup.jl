# ===================================================================
# Spin-up biomass control (params.csv: spinup_biomass)
# ===================================================================
# A spin-up lets the size structure, spatial distribution and food web settle, but
# the population usually settles at a different biomass than the one set in the
# traits (`Biomass`, t/km²). These options bring each agent species back to that
# target without disturbing the structure the spin-up produced:
#
#   none     (default) no adjustment
#   rescale  at the end of the spin-up, every school's abundance is multiplied by
#            target / current biomass (biomass, energy and gonad reserves scale
#            with it)
#   nudge    the same rescaling every `spinup_nudge_days` days (default 30) during
#            the spin-up and once at its end, so prey, predators and density
#            dependence settle at the target density
#
# The rescaling is logged; a large factor means the model's own equilibrium
# biomass differs from the target (see the mortality budget to find out why).
# ===================================================================

const SPINUP_BIOMASS = Ref{Symbol}(:none)
const SPINUP_NUDGE_DAYS = Ref{Int}(30)

"Target biomass (g) of species `sp`: trait Biomass (t/km²) × domain area."
function target_biomass_g(model, sp::Int)
    g = model.depths.grid
    v(n) = Float64(g[findfirst(g.Name .== n), :Value])
    lat0, lat1, lon0, lon1 = v("yllcorner"), v("yulcorner"), v("xllcorner"), v("xurcorner")
    area = abs(lat1 - lat0) * 111.32 * abs(lon1 - lon0) * 111.32 * cos(deg2rad((lat0 + lat1) / 2))
    return Float64(model.individuals.animals[sp].p.Biomass[2][sp]) * 1e6 * area
end

"""
    rescale_to_target_biomass!(model) -> Vector{Float64}

Multiplies the abundance of every live school of each species by
target / current biomass (stochastic rounding; schools rounded to zero die).
Returns the factor applied per species.
"""
function rescale_to_target_biomass!(model)
    factors = Float64[]
    for sp in 1:model.n_species
        d = model.individuals.animals[sp].data
        alive = Array(d.alive); ab = Array(d.abundance); bs = Array(d.biomass_school)
        en = Array(d.energy); re = Array(d.repro_energy)
        live = findall(==(1.0f0), alive)
        current = sum(Float64, bs[live]; init=0.0)
        if current <= 0
            push!(factors, NaN); continue
        end
        f = target_biomass_g(model, sp) / current
        for i in live
            n_new = Int64(floor(ab[i] * f + rand()))
            if n_new <= 0
                alive[i] = 0.0f0; ab[i] = 0; bs[i] = 0.0f0; en[i] = 0.0f0; re[i] = 0.0f0
            else
                r = Float32(n_new / ab[i])
                ab[i] = n_new; bs[i] *= r; en[i] *= r; re[i] *= r
            end
        end
        copyto!(d.alive, alive); copyto!(d.abundance, ab); copyto!(d.biomass_school, bs)
        copyto!(d.energy, en); copyto!(d.repro_energy, re)
        push!(factors, f)
    end
    return factors
end

"Applies the spin-up biomass control for the step starting at `elapsed_minutes`."
function spinup_biomass_control!(model, elapsed_minutes, dt, current_date)
    mode = SPINUP_BIOMASS[]
    (mode === :none || model.spinup <= 0) && return
    in_spinup = elapsed_minutes <= model.spinup
    end_of_spinup = !in_spinup && (elapsed_minutes - dt) <= model.spinup
    nudge_now = false
    if mode === :nudge && in_spinup && elapsed_minutes > 0
        step_days = SPINUP_NUDGE_DAYS[] * 1440
        nudge_now = fld(elapsed_minutes, step_days) != fld(elapsed_minutes - dt, step_days)
    end
    if end_of_spinup || nudge_now
        f = rescale_to_target_biomass!(model)
        @info "Spin-up biomass $(end_of_spinup ? "rescale (end of spin-up)" : "nudge") on $current_date: factor per species = $(round.(f; sigdigits=3))"
    end
    return nothing
end
