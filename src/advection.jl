# ===================================================================
# Reynolds-Number-Weighted Advection by Ocean Currents
# ===================================================================
#
# Every alive agent (INCLUDING pre-recruit larvae, which the behaviour module
# skips) is displaced each timestep by the local current (u, v[, w]) from the 3D
# ocean forcing, weighted by how "passive" it is hydrodynamically:
#
#   nu(T)  = 1.05 * 1.79e-6 / (1 + 0.0337 T + 0.000221 T^2)   seawater kinematic
#            viscosity (m2 s-1; Poiseuille-type fit, +5% for salinity ~35)
#   U      = Swim_velo [body lengths s-1] * L                  cruising speed (m s-1)
#   Re     = U * L / nu                                         fish Reynolds number
#   w(Re)  = 1 / (1 + (Re / Re50)^Re_slope)                     passive fraction
#
#   drift  = [ w + (1 - w) * max(0, 1 - U/|u|) ] * u * dt
#
# Low-Re larvae (viscous regime, Re << Re50) drift with the flow; high-Re fish
# hold station (rheotaxis) unless the current exceeds their swimming speed, and
# then only the excess carries them. Defaults Re50 = 300, Re_slope = 2 bracket the
# ~10-1000 viscous-to-inertial transition reported for larval fishes (Webb &
# Weihs 1986; Fuiman & Webb 1988; Fuiman & Batty 1997).
#
# Agents associated with structure that elected to stay (site fidelity) are not
# advected horizontally (they shelter in the benthic boundary layer).
#
# Controls:
#   params.csv  advection = 1|0          global switch (default 1 if u,v exist)
#   traits.csv  Advection = 1|0          per species (default 1)
#               Re50, Re_slope           passive-transition parameters (optional)
#               Larval_Depth (m)         depth at which pre-recruit larvae drift (optional)
# Cells that are land (bathymetry <= 0, or NaN currents) block movement: the
# agent slides along the coast (x-only or y-only) or stays put. Vertical w
# (positive up, as in MOM6/HYCOM/NEMO) is applied when a "w" variable exists.
# ===================================================================

@inline function seawater_kinematic_viscosity(T::Float32)
    Tc = clamp(T, -2.0f0, 40.0f0)
    return 1.05f0 * 1.79f-6 / (1.0f0 + 0.0337f0 * Tc + 0.000221f0 * Tc * Tc)
end

@inline function _is_wet(i, j, bathy, has_bathy, u)
    (1 <= i <= size(u, 1) && 1 <= j <= size(u, 2)) || return false
    if has_bathy
        return bathy[i, j] > 0.0f0
    end
    return isfinite(u[i, j, 1])
end

@kernel function advection_kernel!(
    x, y, z, pool_x, pool_y, pool_z, reynolds,
    alive, length_arr, stay_flag, age, larval_duration::Float32, larval_depth::Float32,
    u, v, w, has_w::Bool, temp4d, month::Int32,
    bathy, has_bathy::Bool,
    swim_bls::Float32, re50::Float32, re_slope::Float32,
    dt_s::Float32, lonmin::Float32, latmin::Float32, cellsize::Float32,
    depth_res_m::Float32, maxdepth::Float32, apply_flow::Bool
)
    i = @index(Global)
    @inbounds if i <= length(alive) && alive[i] == 1.0f0
        px = pool_x[i]; py = pool_y[i]; pz = pool_z[i]
        nx = size(u, 1); ny = size(u, 2); nz = size(u, 3)
        if 1 <= px <= nx && 1 <= py <= ny && 1 <= pz <= nz
            T = temp4d[px, py, pz, month]
            T = isfinite(T) ? T : 20.0f0
            nu = seawater_kinematic_viscosity(T)
            Lm = max(length_arr[i], 0.1f0) / 1000.0f0
            U = swim_bls * Lm
            Re = U * Lm / nu
            reynolds[i] = Re
            passive = 1.0f0 / (1.0f0 + (Re / re50)^re_slope)

            uu = u[px, py, pz]; vv = v[px, py, pz]
            uu = isfinite(uu) ? uu : 0.0f0
            vv = isfinite(vv) ? vv : 0.0f0
            spd = sqrt(uu * uu + vv * vv)
            excess = spd > 0.0f0 ? max(0.0f0, 1.0f0 - U / spd) : 0.0f0
            frac = passive + (1.0f0 - passive) * excess
            sheltered = stay_flag[i] == 1.0f0

            if apply_flow && !sheltered && frac > 0.0f0 && spd > 0.0f0
                lat = y[i]
                dlat = frac * vv * dt_s / 111320.0f0
                dlon = frac * uu * dt_s / (111320.0f0 * max(cos(lat * 0.0174532925f0), 0.05f0))
                nxp = x[i] + dlon; nyp = y[i] + dlat
                ci = unsafe_trunc(Int, floor((nxp - lonmin) / cellsize)) + 1
                cj = unsafe_trunc(Int, floor((nyp - latmin) / cellsize)) + 1
                if _is_wet(ci, cj, bathy, has_bathy, u)
                    x[i] = nxp; y[i] = nyp; pool_x[i] = ci; pool_y[i] = cj
                else
                    # slide along the coast: try each component alone
                    ci2 = unsafe_trunc(Int, floor((nxp - lonmin) / cellsize)) + 1
                    if _is_wet(ci2, py, bathy, has_bathy, u)
                        x[i] = nxp; pool_x[i] = ci2
                    else
                        cj2 = unsafe_trunc(Int, floor((nyp - latmin) / cellsize)) + 1
                        if _is_wet(px, cj2, bathy, has_bathy, u)
                            y[i] = nyp; pool_y[i] = cj2
                        end
                    end
                end

                if has_w
                    ww = w[px, py, pz]
                    ww = isfinite(ww) ? ww : 0.0f0
                    z[i] = z[i] - frac * ww * dt_s       # w positive upward, z positive down
                end
            end

            # pre-recruit larvae held at their pelagic depth (Larval_Depth trait)
            if larval_depth > 0.0f0 && age[i] < larval_duration
                z[i] = larval_depth
            end

            # keep inside the water column
            zb = maxdepth
            if has_bathy
                b = bathy[pool_x[i], pool_y[i]]
                zb = b > 0.0f0 ? min(maxdepth, b - 0.5f0) : maxdepth
            end
            z[i] = clamp(z[i], 0.5f0, max(zb, 0.5f0))
            pool_z[i] = clamp(unsafe_trunc(Int, ceil(z[i] / depth_res_m)), 1, nz)
        end
    end
end

"True when currents exist, the global switch is on and the species is advected."
function advection_active(model, sp::Int)
    envi = model.environment
    has_uv = haskey(envi.data, "u") && haskey(envi.data, "v") && ndims(envi.data["u"]) == 3
    return has_uv && RUNTIME_FLAGS[:advection] &&
           trait_value(model.individuals.animals[sp].p, :Advection, sp, 1.0) != 0
end

"""
    advect!(model, sp)

Apply current-driven displacement to every alive agent of species `sp` and
record each agent's Reynolds number. Requires "u" and "v" in the environment
(3D ocean forcing); otherwise only Re is updated (useful as an output).
"""
function advect!(model, sp::Int)
    envi = model.environment
    data = model.individuals.animals[sp].data
    p = model.individuals.animals[sp].p
    arch = model.arch
    haskey(envi.data, "temp") || return nothing

    has_uv = haskey(envi.data, "u") && haskey(envi.data, "v") && ndims(envi.data["u"]) == 3
    apply_flow = advection_active(model, sp)
    grid = model.depths.grid
    gv(name) = Float32(grid[grid.Name .== name, :Value][1])
    lonres = Int(gv("lonres")); latres = Int(gv("latres")); depthres = Int(gv("depthres"))
    cs = gv("cellsize"); lonmin = gv("xllcorner"); latmin = gv("yulcorner") - latres * cs
    maxdepth = gv("depthmax"); dz = maxdepth / depthres

    u = has_uv ? envi.data["u"] : array_type(arch)(zeros(Float32, lonres, latres, depthres))
    v = has_uv ? envi.data["v"] : u
    has_w = has_uv && haskey(envi.data, "w") && ndims(envi.data["w"]) == 3
    w = has_w ? envi.data["w"] : u
    bathy, has_bathy = bathymetry_device(model)

    k! = advection_kernel!(device(arch), 256, (length(data.x),))
    k!(data.x, data.y, data.z, data.pool_x, data.pool_y, data.pool_z, data.reynolds,
       data.alive, data.length, data.stay_flag, data.age,
       Float32(trait_value(p, :Larval_Duration, sp, 0.0)), Float32(trait_value(p, :Larval_Depth, sp, -1.0)),
       u, v, w, has_w, envi.data["temp"], Int32(clamp(envi.ts, 1, size(envi.data["temp"], 4))),
       bathy, has_bathy,
       Float32(trait_value(p, :Swim_velo, sp, 1.0)),
       Float32(trait_value(p, :Re50, sp, 300.0)), Float32(trait_value(p, :Re_slope, sp, 2.0)),
       Float32(model.dt * 60.0), lonmin, latmin, cs, dz, maxdepth, apply_flow)
    KernelAbstractions.synchronize(device(arch))
    return nothing
end
