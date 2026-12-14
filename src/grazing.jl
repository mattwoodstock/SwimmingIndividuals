# ===================================================================
# Grazing on benthic primary producers (seagrass, macroalgae, algal turf)
# ===================================================================
# Herbivores and grazers (green sea turtle, manatee, queen conch, parrotfish, ...)
# feed on bottom habitat rather than on resource groups. A species grazes when its
# traits name the habitat types it feeds on:
#
#   Graze_Habitat    habitat types, `;`-separated (e.g. "seagrass;coral_reef"); the
#                    benthic_raster / structures layers of the scenario
#   Graze_Ration     maximum daily intake on full cover (g forage per g body per day)
#   Graze_ED         energy density of the forage (J per g wet weight; default 2500,
#                    seagrass ~ 2000-3000, macroalgae ~ 2500-4000)
#   Graze_Half       habitat cover at which intake is half the maximum (default 0.2)
#   Graze_Band_m     agent must be within this height above the sea floor (default 5)
#
# Intake per step = Graze_Ration * C / (C + Graze_Half) * W * N * dt/1 day, with C the
# summed cover of the grazed habitat types in the agent's cell. It is added to the
# agent's ration (energy and biomass) before energetics, so assimilation follows the
# species' Egestion / SDA / Excretion coefficients. Forage is not depleted.
# ===================================================================

"""
    graze!(model, sp)

Adds grazing intake to the ration of every live agent of species `sp` (no-op unless
the species has a `Graze_Habitat` trait and the benthic module is loaded).
"""
function graze!(model, sp::Int)
    p = model.individuals.animals[sp].p
    habitat = strip(string(trait_value(p, :Graze_Habitat, sp, "")))
    isempty(habitat) && return nothing
    b = BENTHIC[]
    b === nothing && return nothing
    types = [b.type_index[t] for t in lowercase.(strip.(split(habitat, ';'))) if haskey(b.type_index, t)]
    isempty(types) && return nothing
    ration = Float64(trait_value(p, :Graze_Ration, sp, 0.02))
    ed = Float64(trait_value(p, :Graze_ED, sp, 2500.0))
    half = Float64(trait_value(p, :Graze_Half, sp, 0.2))
    band = Float64(trait_value(p, :Graze_Band_m, sp, 5.0))
    step = model.dt / 1440.0

    d = model.individuals.animals[sp].data
    alive = Array(d.alive); px = Array(d.pool_x); py = Array(d.pool_y); z = Array(d.z)
    w = Array(d.biomass_ind); n = Array(d.abundance)
    re = Array(d.ration_energy); rb = Array(d.ration_biomass)
    I = b.intensity
    bathy = bathymetry_depth_cpu(model)
    has_bathy = bathy !== nothing
    for i in eachindex(alive)
        alive[i] == 1.0f0 || continue
        x, y = px[i], py[i]
        (1 <= x <= size(I, 1) && 1 <= y <= size(I, 2)) || continue
        if has_bathy
            bottom = bathy[x, y]
            (bottom > 0 && bottom - z[i] > band) && continue
        end
        C = 0.0
        for t in types
            C += I[x, y, t]
        end
        C <= 0 && continue
        intake_g = ration * C / (C + half) * w[i] * n[i] * step
        rb[i] += intake_g
        re[i] += intake_g * ed
    end
    copyto!(d.ration_energy, re); copyto!(d.ration_biomass, rb)
    return nothing
end
