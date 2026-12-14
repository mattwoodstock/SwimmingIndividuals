# ===================================================================
# Pathfinding and Movement Helpers (CPU-based)
# ===================================================================

"""
    find_path(capacity, start, goal)

Calculates a path from start to goal using the A* algorithm and linear indexing.
Optimized to minimize node exploration and dictionary overhead.
"""
function find_path(capacity::Matrix{Float32}, start::Tuple{Int,Int}, goal::Tuple{Int,Int})
    lonres, latres = size(capacity)
    
    # --- Option 2: Linear Indexing ---
    @inline to_idx(x, y) = (y - 1) * lonres + x
    @inline from_idx(i) = (mod1(i, lonres), div(i - 1, lonres) + 1)
    
    start_idx = to_idx(start...)
    goal_idx = to_idx(goal...)
    
    # --- Option 1: A* Algorithm ---
    # Costs from start to node
    g_score = Dict{Int, Float32}()
    g_score[start_idx] = 0.0f0
    
    # Heuristic: Euclidean distance to goal
    heuristic(idx) = begin
        curr_x, curr_y = from_idx(idx)
        goal_x, goal_y = from_idx(goal_idx)
        return sqrt(Float32((curr_x - goal_x)^2 + (curr_y - goal_y)^2))
    end
    
    # Estimated total cost (g + heuristic)
    f_score = Dict{Int, Float32}()
    f_score[start_idx] = heuristic(start_idx)
    
    # open_set is a binary min-heap of (f_score, node) with lazy deletion.
    # This replaces the previous O(n)-per-pop linear scan, which dominated
    # pathfinding cost for any non-trivial grid.
    came_from = Dict{Int, Int}()
    closed    = Set{Int}()

    heap_push!(h, item) = begin
        push!(h, item)
        i = length(h)
        @inbounds while i > 1
            p = i >> 1
            h[p][1] <= h[i][1] && break
            h[p], h[i] = h[i], h[p]
            i = p
        end
    end
    heap_pop!(h) = begin
        top = h[1]
        n = length(h)
        @inbounds h[1] = h[n]
        pop!(h); n -= 1
        i = 1
        @inbounds while true
            l = 2i; r = 2i + 1; s = i
            (l <= n && h[l][1] < h[s][1]) && (s = l)
            (r <= n && h[r][1] < h[s][1]) && (s = r)
            s == i && break
            h[i], h[s] = h[s], h[i]
            i = s
        end
        return top
    end

    heap = Tuple{Float32, Int}[(f_score[start_idx], start_idx)]

    # Search directions (including diagonals)
    directions = [(1,0), (-1,0), (0,1), (0,-1), (1,1), (-1,-1), (1,-1), (-1,1)]

    while !isempty(heap)
        _, current = heap_pop!(heap)
        current in closed && continue

        # Path Found: Reconstruct and return
        if current == goal_idx
            path = Tuple{Int, Int}[]
            curr = current
            while curr != start_idx
                pushfirst!(path, from_idx(curr))
                curr = came_from[curr]
            end
            pushfirst!(path, start)
            return path
        end

        push!(closed, current)

        cx, cy = from_idx(current)
        for (dx, dy) in directions
            nx, ny = cx + dx, cy + dy

            if 1 <= nx <= lonres && 1 <= ny <= latres
                if capacity[nx, ny] > 0
                    neighbor = to_idx(nx, ny)
                    neighbor in closed && continue
                    # Cost: 1.0 for cardinal, ~1.41 for diagonal
                    step_cost = (dx == 0 || dy == 0) ? 1.0f0 : 1.414f0
                    tentative_g = g_score[current] + step_cost

                    if tentative_g < get(g_score, neighbor, Inf32)
                        came_from[neighbor] = current
                        g_score[neighbor] = tentative_g
                        f = tentative_g + heuristic(neighbor)
                        f_score[neighbor] = f
                        heap_push!(heap, (f, neighbor))
                    end
                end
            end
        end
    end
    return nothing
end

"""
    reachable_point(...)

Calculates the furthest point an agent can reach along a path given a distance budget.
Uses a consistent random offset for the journey to provide a realistic 'drunken walk'.
"""
function reachable_point(rng::AbstractRNG, current_pos::Tuple{Float32, Float32}, path::Vector{Tuple{Int, Int}}, max_distance::Float64, latmax::Float64, lonmin::Float64, cell_size::Float64, lonres::Int, latres::Int)
    
    # Generate a consistent random offset for this specific journey.
    rand_dx = rand(rng)
    rand_dy = rand(rng)

    function grid_to_coords(cell::Tuple{Int, Int})
        lon_idx, lat_idx = cell
        lon = lonmin + (lon_idx - 1 + rand_dx) * cell_size
        flipped_lat_idx = (latres - lat_idx) + 1
        lat = latmax - (flipped_lat_idx - 1 + rand_dy) * cell_size
        return (lat, lon)
    end

    total_distance = 0.0
    prev_lat, prev_lon = current_pos

    # Start at i = 2 to eliminate vibration at the start of the path.
    for i in 2:length(path)
        lat, lon = grid_to_coords(path[i])
        d = haversine(prev_lat, prev_lon, lat, lon)
        
        if total_distance + d > max_distance
            epsilon = 1e-6 
            if d > epsilon
                remaining_dist = max_distance - total_distance
                frac = remaining_dist / d

                interp_lat = prev_lat + frac * (lat - prev_lat)
                interp_lon = prev_lon + frac * (lon - prev_lon)
            
                grid_x = clamp(Int(floor((interp_lon - lonmin) / cell_size) + 1), 1, lonres)
                grid_y = clamp(latres - Int(floor((latmax - interp_lat) / cell_size)), 1, latres)

                return (interp_lat, interp_lon, grid_y, grid_x)
            else
                grid_x = clamp(Int(floor((prev_lon - lonmin) / cell_size) + 1), 1, lonres)
                grid_y = clamp(latres - Int(floor((latmax - prev_lat) / cell_size)), 1, latres)
                return (prev_lat, prev_lon, grid_y, grid_x)
            end
        end
        
        total_distance += d
        prev_lat, prev_lon = lat, lon
    end

    final_cell = path[end]
    final_lat, final_lon = grid_to_coords(final_cell)
    return (final_lat, final_lon, final_cell[2], final_cell[1])
end

function nearest_suitable_habitat(rng::AbstractRNG, habitat::Matrix{<:Real}, start_latlon::Tuple{<:Real, <:Real}, start_pool::Tuple{<:Integer,<:Integer}, max_distance_m::Real, latmax::Real, lonmin::Real, cellsize_deg::Real)
    R = 6371000.0
    lonres, latres = size(habitat)
    
    get_neighbors(x, y) = [(x+dx, y+dy) for (dx, dy) in ((-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)) if 1<=x+dx<=lonres && 1<=y+dy<=latres]
    random_point_in_cell(cell) = (latmax - ((latres - cell[2] + 1) - 1 + rand(rng)) * cellsize_deg, lonmin + (cell[1] - 1 + rand(rng)) * cellsize_deg)

    visited = falses(lonres, latres)
    queue = [start_pool]
    visited[start_pool...] = true
    
    goal_cell = nothing
    while !isempty(queue)
        current = popfirst!(queue)
        if habitat[current...] > 0
            goal_cell = current
            break
        end
        for neighbor in get_neighbors(current[1], current[2])
            if !visited[neighbor...]
                visited[neighbor...] = true
                push!(queue, neighbor)
            end
        end
    end

    isnothing(goal_cell) && return nothing

    goal_latlon = random_point_in_cell(goal_cell)
    dist_m = haversine(start_latlon[1], start_latlon[2], goal_latlon[1], goal_latlon[2])

    if dist_m <= max_distance_m
        new_latlon = goal_latlon
    else
        φ1, λ1 = deg2rad(start_latlon[1]), deg2rad(start_latlon[2])
        φ2, λ2 = deg2rad(goal_latlon[1]), deg2rad(goal_latlon[2])
        Δλ = λ2 - λ1
        θ = atan(sin(Δλ) * cos(φ2), cos(φ1) * sin(φ2) - sin(φ1) * cos(φ2) * cos(Δλ))
        δ = max_distance_m / R
        new_φ = asin(sin(φ1) * cos(δ) + cos(φ1) * sin(δ) * cos(θ))
        new_λ = λ1 + atan(sin(θ) * sin(δ) * cos(φ1), cos(δ) - sin(φ1) * sin(new_φ))
        new_latlon = (rad2deg(new_φ), rad2deg(new_λ))
    end

    new_lon_idx = clamp(floor(Int, (new_latlon[2] - lonmin) / cellsize_deg) + 1, 1, lonres)
    new_lat_idx = clamp(latres - floor(Int, (latmax - new_latlon[1]) / cellsize_deg), 1, latres)

    return new_latlon[1], new_latlon[2], new_lon_idx, new_lat_idx
end

# ===================================================================
# Specialized Movement Kernels (DVM and Diving)
# ===================================================================
#
# Both kernels now "perceive" the water column they move through:
#   * the sea floor (bathymetry) is never crossed,
#   * with Env_Limited_Migration = 1 an animal will not enter a layer whose
#     temperature is outside [Temp_Min, Temp_Max] or whose O2 < O2_Min (it stops
#     at the last acceptable depth and treats it as its target),
#   * with Prey_Tracking = 1 the target depth drawn from the day/night depth
#     distribution is shifted to the most prey-rich layer within
#     +/- Prey_Tracking_Window_m of the draw,
#   * with Z_Reference = bottom the day/night depth distributions are read as
#     HEIGHT ABOVE THE SEA FLOOR (demersal / reef-associated species).
# Foraging while in transit is handled in behavior.jl (Forage_In_Transit). All of
# these are per-species traits.csv columns, and the params.csv switch
# `migration_perception = 0` turns every one of them off (legacy behaviour).

# Shared layer check used by the DVM and dive kernels.
@inline function _layer_ok(zc, px, py, temp4d, month, o2, has_o2, bathy, has_bathy,
                           depth_res_m, env_limited, tmin, tmax, o2min)
    nz = size(temp4d, 3)
    if has_bathy
        b = bathy[px, py]
        (b > 0.0f0 && zc > b - 0.5f0) && return false
    end
    if env_limited
        k = clamp(unsafe_trunc(Int, ceil(zc / depth_res_m)), 1, nz)
        T = temp4d[px, py, k, month]
        (isfinite(T) && (T < tmin || T > tmax)) && return false
        if has_o2
            O = o2[px, py, k]
            (isfinite(O) && O < o2min) && return false
        end
    end
    return true
end

@kernel function dvm_action_kernel!(
    alive, mig_status, z, target_z, pool_x, pool_y, pool_z, active, gut_fullness, len_arr,
    is_weak_migrator::Bool, swim_speed_bls::Float32,
    maxdepth, depth_res_m, depthres, t, dt,
    temp4d, month::Int32, o2, has_o2::Bool, bathy, has_bathy::Bool,
    env_limited::Bool, tmin::Float32, tmax::Float32, o2min::Float32, rand_vals
)
    ind = @index(Global)
    @inbounds if alive[ind] == 1.0
        my_status = mig_status[ind]
        my_z = z[ind]
        px = clamp(pool_x[ind], 1, size(temp4d, 1)); py = clamp(pool_y[ind], 1, size(temp4d, 2))
        swim_speed = 4.0f0 # Migration velocity in meters per minute
        z_increment = swim_speed * Float32(dt)
        is_daytime = (360.0f0 <= t < 1080.0f0)

        if is_daytime
            if my_status == 0.0f0 || my_status == 2.0f0
                mig_status[ind] = 2.0f0
                cand = min(target_z[ind], my_z + z_increment)
                if _layer_ok(cand, px, py, temp4d, month, o2, has_o2, bathy, has_bathy,
                             depth_res_m, env_limited, tmin, tmax, o2min)
                    z[ind] = cand
                else
                    target_z[ind] = my_z            # perceived limit: settle here
                end
                if z[ind] >= target_z[ind]; mig_status[ind] = -1.0f0; end
            end
        else
            if my_status == -1.0f0 && (t < 1080.0f0 + dt) && (t >= 1080.0f0)
                hunger_threshold = rand_vals[ind]
                is_hungry = (gut_fullness[ind] < hunger_threshold)
                can_ascend = !is_weak_migrator || is_hungry
                if can_ascend
                    mig_status[ind] = 1.0f0
                    my_status = 1.0f0
                end
            end
            if my_status == 1.0f0
                cand = max(1.0f0, max(target_z[ind], my_z - z_increment))
                if _layer_ok(cand, px, py, temp4d, month, o2, has_o2, bathy, has_bathy,
                             depth_res_m, env_limited, tmin, tmax, o2min)
                    z[ind] = cand
                else
                    target_z[ind] = my_z
                end
                if z[ind] <= target_z[ind]; mig_status[ind] = 0.0f0; end
            end
        end
        if has_bathy
            b = bathy[px, py]
            b > 0.0f0 && (z[ind] = min(z[ind], max(0.5f0, b - 0.5f0)))
        end
        @inbounds pool_z[ind] = clamp(ceil(Int, z[ind] / depth_res_m), 1, depthres)
        @inbounds active[ind] += dt
    end
end

"Environment arrays + limits used by the migration kernels (dummies when absent)."
function _migration_env(model, sp)
    envi = model.environment; arch = model.arch
    p = model.individuals.animals[sp].p
    on = RUNTIME_FLAGS[:migration_perception]
    env_limited = on && trait_value(p, :Env_Limited_Migration, sp, 0.0) != 0
    has_o2 = haskey(envi.data, "o2") && ndims(envi.data["o2"]) == 3
    o2 = has_o2 ? envi.data["o2"] : array_type(arch)(zeros(Float32, 1, 1, 1))
    bathy, has_bathy = bathymetry_device(model)
    temp4d = haskey(envi.data, "temp") ? envi.data["temp"] : array_type(arch)(fill(20.0f0, 1, 1, 1, 1))
    month = Int32(clamp(envi.ts, 1, size(temp4d, 4)))
    return (temp4d=temp4d, month=month, o2=o2, has_o2=has_o2, bathy=bathy, has_bathy=has_bathy,
            env_limited=env_limited,
            tmin=Float32(trait_value(p, :Temp_Min, sp, -100.0)), tmax=Float32(trait_value(p, :Temp_Max, sp, 100.0)),
            o2min=Float32(trait_value(p, :O2_Min, sp, -1.0)))
end

"Raw draws (m) from the species' day or night depth mixture (depth or height above bottom)."
function depth_mixture_draws(model, sp::Int, is_day::Bool, n::Integer)
    dist = is_day ? model.depths.focal_day[sp, :] : model.depths.focal_night[sp, :]
    return Float32.(gaussmix(n, dist.mu1, dist.mu2, dist.mu3, dist.sigma1, dist.sigma2, dist.sigma3,
                             dist.lambda1, dist.lambda2))
end

"""
    draw_depth_targets(model, sp, is_day, pool_x, pool_y) -> Vector{Float32}

Target depths (m, positive down) for every agent slot: a draw from the species'
day or night depth mixture; for Z_Reference = bottom species the draw is height
above the local sea floor; with Prey_Tracking the draw is moved to the richest
prey layer within the tracking window. Always clamped inside the water column.
"""
function draw_depth_targets(model, sp::Int, is_day::Bool, pool_x::AbstractVector, pool_y::AbstractVector;
                            lengths::Union{Nothing,AbstractVector}=nothing)
    p = model.individuals.animals[sp].p
    n = length(pool_x)
    draws = depth_mixture_draws(model, sp, is_day, n)
    grid = model.depths.grid
    maxdepth = Float32(grid[grid.Name .== "depthmax", :Value][1])
    depthres = Int(grid[grid.Name .== "depthres", :Value][1]); dz = maxdepth / depthres
    bathy = bathymetry_depth_cpu(model)
    bottom_ref = lowercase(string(trait_value(p, :Z_Reference, sp, "surface"))) == "bottom"
    on = RUNTIME_FLAGS[:migration_perception]
    track = on && trait_value(p, :Prey_Tracking, sp, 0.0) != 0
    window = Float32(trait_value(p, :Prey_Tracking_Window_m, sp, 50.0))

    res_cpu = track ? Array(model.resources.biomass) : nothing
    if track
        rt = model.resource_trait
        res_mean_size = [exp((log(rt.Min_Size[r]) + log(rt.Max_Size[r])) / 2) for r in 1:nrow(rt)]
        pmin = Float32(trait_value(p, :Min_Prey, sp, 0.0)); pmax = Float32(trait_value(p, :Max_Prey, sp, 1.0))
    end

    out = similar(draws)
    @inbounds for i in 1:n
        px = pool_x[i]; py = pool_y[i]
        inb = 1 <= px <= size(model.capacities, 1) && 1 <= py <= size(model.capacities, 2)
        floor_z = (bathy !== nothing && inb && bathy[px, py] > 0) ? min(maxdepth, bathy[px, py] - 0.5f0) : maxdepth
        zt = bottom_ref ? floor_z - abs(draws[i]) : draws[i]
        if track && inb
            L = lengths === nothing ? 0.0f0 : Float32(lengths[i])
            kmin = clamp(ceil(Int, max(zt - window, 0.5f0) / dz), 1, depthres)
            kmax = clamp(ceil(Int, min(zt + window, floor_z) / dz), 1, depthres)
            best = -1.0f0; kbest = 0
            for k in kmin:kmax
                s = 0.0f0
                for r in 1:size(res_cpu, 4)
                    (L == 0 || (pmin * L <= res_mean_size[r] <= pmax * L)) && (s += res_cpu[px, py, k, r])
                end
                s > best && (best = s; kbest = k)
            end
            kbest > 0 && best > 0 && (zt = (kbest - 0.5f0) * dz)
        end
        out[i] = clamp(zt, 1.0f0, max(1.0f0, floor_z))
    end
    return out
end

function dvm_action!(model::MarineModel, sp::Int, is_weak_migrator::Bool)
    arch = model.arch
    data = model.individuals.animals[sp].data
    p_cpu = model.individuals.animals[sp].p
    swim_speed_bls = Float32(p_cpu.Swim_velo.second[sp])
    grid = model.depths.grid
    maxdepth = grid[grid.Name .== "depthmax", :Value][1]
    depthres = Int(grid[grid.Name .== "depthres", :Value][1])
    depth_res_m = maxdepth / depthres
    t = model.t; dt = model.dt

    # New day / night targets at the light transitions (perception-aware).
    if (t >= 360.0 && t < 360.0 + dt) || (t >= 1080.0 && t < 1080.0 + dt)
        is_day = t < 1080.0
        targets = draw_depth_targets(model, sp, is_day, Array(data.pool_x), Array(data.pool_y);
                                     lengths=Array(data.length))
        copyto!(data.target_z, targets)
    end

    e = _migration_env(model, sp)
    rv = array_type(arch)(rand(Float32, length(data.x)))
    kernel! = dvm_action_kernel!(device(arch), 256, (length(data.x),))
    kernel!(data.alive, data.mig_status, data.z, data.target_z, data.pool_x, data.pool_y, data.pool_z,
            data.active, data.gut_fullness, data.length, is_weak_migrator, swim_speed_bls,
            Float32(maxdepth), Float32(depth_res_m), depthres, Float32(t), Float32(dt),
            e.temp4d, e.month, e.o2, e.has_o2, e.bathy, e.has_bathy,
            e.env_limited, e.tmin, e.tmax, e.o2min, rv)
    KernelAbstractions.synchronize(device(arch))
end

# Dive state machine:  0 surface -> 1 descending -> 3 bottom (foraging) -> 2 ascending -> 0
# `interval` counts down the remaining bottom time (status 3) or surface time (status 0).
@kernel function dive_action_kernel!(
    alive, dive_status, z, target_z, pool_x, pool_y, pool_z, active, interval,
    surface_z::Float32, swim_speed::Float32, depth_res_m, depthres, dt,
    bottom_time::Float32, surface_time::Float32,
    temp4d, month::Int32, o2, has_o2::Bool, bathy, has_bathy::Bool,
    env_limited::Bool, tmin::Float32, tmax::Float32, o2min::Float32
)
    ind = @index(Global)
    @inbounds if alive[ind] == 1.0f0
        status = dive_status[ind]
        px = clamp(pool_x[ind], 1, size(temp4d, 1)); py = clamp(pool_y[ind], 1, size(temp4d, 2))
        curr_z = z[ind]
        z_increment = swim_speed * Float32(dt)
        if status == 1.0f0                      # descending toward the dive target
            t_z = target_z[ind]
            cand = min(t_z, curr_z + z_increment)
            if _layer_ok(cand, px, py, temp4d, month, o2, has_o2, bathy, has_bathy,
                         depth_res_m, env_limited, tmin, tmax, o2min)
                z[ind] = cand
            else
                target_z[ind] = curr_z
            end
            if z[ind] >= target_z[ind] - 0.5f0
                dive_status[ind] = 3.0f0
                interval[ind] = bottom_time
            end
        elseif status == 3.0f0                  # bottom phase
            interval[ind] -= dt
            if interval[ind] <= 0.0f0; dive_status[ind] = 2.0f0; end
        elseif status == 2.0f0                  # ascending back to the surface layer
            new_z = max(surface_z, curr_z - z_increment)
            z[ind] = new_z
            if new_z <= surface_z
                dive_status[ind] = 0.0f0
                interval[ind] = surface_time
            end
        else                                    # at the surface: recover
            interval[ind] = max(0.0f0, interval[ind] - dt)
        end
        if has_bathy
            b = bathy[px, py]
            b > 0.0f0 && (z[ind] = min(z[ind], max(0.5f0, b - 0.5f0)))
        end
        pool_z[ind] = clamp(ceil(Int, z[ind] / depth_res_m), 1, depthres)
        active[ind] += dt
    end
end

function dive_action!(model::MarineModel, sp::Int)
    arch  = model.arch
    data  = model.individuals.animals[sp].data
    p_cpu = model.individuals.animals[sp].p
    grid  = model.depths.grid
    maxdepth    = grid[grid.Name .== "depthmax", :Value][1]
    depthres    = Int(grid[grid.Name .== "depthres", :Value][1])
    depth_res_m = maxdepth / depthres
    t  = model.t
    dt = model.dt
    surface_z = 5.0f0
    swim_speed = 5.0f0

    is_day = (360.0 <= t < 1080.0)
    dmin = Float32(trait_value(p_cpu, is_day ? :Dive_Min_Day : :Dive_Min_Night, sp, 0.0))
    dmax = Float32(trait_value(p_cpu, is_day ? :Dive_Max_Day : :Dive_Max_Night, sp, 0.0))
    bottom_time  = Float32(trait_value(p_cpu, :Dive_Interval, sp, 0.0))
    surface_time = Float32(trait_value(p_cpu, :Surface_Interval, sp, 0.0))

    # ---- CPU-side trigger: rested, hungry surface animals begin a NEW dive ----
    status_cpu = Array(data.mig_status)
    gut_cpu    = Array(data.gut_fullness)
    target_cpu = Array(data.target_z)
    interval_cpu = Array(data.interval)
    starting = [i for i in eachindex(status_cpu)
                if status_cpu[i] == 0.0f0 && interval_cpu[i] <= 0.0f0 && gut_cpu[i] < rand(Float32) * 0.5f0]
    if !isempty(starting)
        # Fresh dive depth within the species' range, then (optionally) steered to
        # prey and always kept above the sea floor.
        on = RUNTIME_FLAGS[:migration_perception]
        track = on && trait_value(p_cpu, :Prey_Tracking, sp, 0.0) != 0
        px = Array(data.pool_x)[starting]; py = Array(data.pool_y)[starting]
        steered = track ? draw_depth_targets(model, sp, is_day, px, py; lengths=Array(data.length)[starting]) : nothing
        bathy = bathymetry_depth_cpu(model)
        for (k, i) in enumerate(starting)
            d = dmax > dmin ? dmin + rand(Float32) * (dmax - dmin) : max(dmax, surface_z + 50.0f0)
            if steered !== nothing && dmin <= steered[k] <= max(dmax, dmin)
                d = steered[k]
            end
            if bathy !== nothing && 1 <= px[k] <= size(bathy, 1) && 1 <= py[k] <= size(bathy, 2) && bathy[px[k], py[k]] > 0
                d = min(d, bathy[px[k], py[k]] - 0.5f0)
            end
            target_cpu[i] = max(d, surface_z + 1.0f0)
            status_cpu[i] = 1.0f0
        end
        copyto!(data.mig_status, status_cpu)
        copyto!(data.target_z,   target_cpu)
    end

    e = _migration_env(model, sp)
    kernel! = dive_action_kernel!(device(arch), 256, (length(data.x),))
    kernel!(data.alive, data.mig_status, data.z, data.target_z, data.pool_x, data.pool_y, data.pool_z,
            data.active, data.interval, surface_z, swim_speed, Float32(depth_res_m), depthres, Float32(dt),
            bottom_time, surface_time,
            e.temp4d, e.month, e.o2, e.has_o2, e.bathy, e.has_bathy,
            e.env_limited, e.tmin, e.tmax, e.o2min)
    KernelAbstractions.synchronize(device(arch))
end

# ===================================================================
# General Habitat-Seeking Movement
# ===================================================================

# Per-species A* path cache, kept while the habitat (capacity) field is unchanged.
# Paths are a pure function of (habitat, start, goal), so reusing one is exact. The
# cache is dropped when the field changes and capped in size.
const _PATH_CACHE_MAX = 500_000
function habitat_path_cache!(model, sp::Int, habitat::Matrix{Float32})
    caches = get!(() -> Dict{Int, Any}(), model_cache(model), :path_cache)
    entry = get(caches, sp, nothing)
    if entry === nothing || entry.habitat != habitat || length(entry.paths) > _PATH_CACHE_MAX
        entry = (habitat = copy(habitat), paths = Dict{Tuple{Int, Int}, Vector{Tuple{Int,Int}}}())
        caches[sp] = entry
    end
    return entry.paths::Dict{Tuple{Int, Int}, Vector{Tuple{Int,Int}}}
end

function movement_toward_habitat!(model::MarineModel, sp::Int, time::AbstractArray)
    arch = model.arch; animal_data = model.individuals.animals[sp].data; animal_param = model.individuals.animals[sp].p
    # Read-only host views (no copy on the CPU); the new_* arrays below are the copies.
    cpu_time = host_array(time); cpu_x, cpu_y, cpu_z = host_array(animal_data.x), host_array(animal_data.y), host_array(animal_data.z)
    cpu_pool_x, cpu_pool_y, cpu_pool_z = host_array(animal_data.pool_x), host_array(animal_data.pool_y), host_array(animal_data.pool_z)
    cpu_length = host_array(animal_data.length); cpu_alive = host_array(animal_data.alive)
    # Site fidelity (benthic.jl): agents flagged to stay on their structure skip the
    # horizontal habitat-seeking step this timestep (they still forage).
    cpu_stay = host_array(animal_data.stay_flag)
    bathy = bathymetry_depth_cpu(model)
    bottom_ref = lowercase(string(trait_value(animal_param, :Z_Reference, sp, "surface"))) == "bottom"
    hab_heights = bottom_ref ? abs.(depth_mixture_draws(model, sp, 360.0 <= model.t < 1080.0, length(cpu_x))) : Float32[]

    new_x, new_y, new_z = copy(cpu_x), copy(cpu_y), copy(cpu_z)
    new_pool_x, new_pool_y, new_pool_z = copy(cpu_pool_x), copy(cpu_pool_y), copy(cpu_pool_z)
    
    month = model.environment.ts; habitat = host_array(model.capacities[:, :, month, sp]); grid = model.depths.grid
    latmax = grid[grid.Name .== "yulcorner", :Value][1]; lonmin = grid[grid.Name .== "xllcorner", :Value][1]; cell_size = grid[grid.Name .== "cellsize", :Value][1]
    lonres, latres = size(habitat); maxdepth = grid[grid.Name .== "depthmax", :Value][1]; depthres = Int(grid[grid.Name .== "depthres", :Value][1]); depth_res_m = maxdepth / depthres
    if any(>(0), habitat)
        # --- OPTIMIZATION: Path Cache for Memoization ---
        # A* paths depend only on the habitat field and the (start, goal) pair, so they
        # are cached for as long as the habitat field is unchanged (normally a month).
        path_cache = habitat_path_cache!(model, sp, habitat)
        cache_lock = ReentrantLock()

        swim_velo = animal_param.Swim_velo[2][sp]
        move_cap_km_day = haskey(animal_param, :Move_Max_km_day) ?
            Float64(animal_param.Move_Max_km_day[2][sp]) : 60.0
        disp_cap_m = move_cap_km_day * 1000.0 * (model.dt / 1440.0)

        _habitat_moves!(new_x, new_y, new_z, new_pool_x, new_pool_y, new_pool_z,
                        cpu_x, cpu_y, cpu_z, cpu_pool_x, cpu_pool_y, cpu_time, cpu_length,
                        cpu_alive, cpu_stay, habitat, swim_velo, disp_cap_m, maxdepth,
                        depth_res_m, depthres, lonres, latres, latmax, lonmin, cell_size,
                        sp, path_cache, cache_lock)
    end

    # Keep agents inside the water column of their (possibly new) cell; demersal
    # (Z_Reference = bottom) species are re-positioned at their preferred height
    # above the local sea floor.
    if bathy !== nothing
        @inbounds for ind in eachindex(new_z)
            cpu_alive[ind] == 1.0 || continue
            px, py = new_pool_x[ind], new_pool_y[ind]
            (1 <= px <= lonres && 1 <= py <= latres) || continue
            b = bathy[px, py]
            b > 0 || continue
            floor_z = min(Float32(maxdepth), b - 0.5f0)
            if bottom_ref && cpu_time[ind] > 0
                new_z[ind] = clamp(floor_z - hab_heights[ind], 1.0f0, max(1.0f0, floor_z))
            else
                new_z[ind] = clamp(new_z[ind], 1.0f0, max(1.0f0, floor_z))
            end
            new_pool_z[ind] = clamp(ceil(Int, new_z[ind] / depth_res_m), 1, depthres)
        end
    end

    copyto!(animal_data.x, new_x); copyto!(animal_data.y, new_y); copyto!(animal_data.z, new_z)
    copyto!(animal_data.pool_x, new_pool_x); copyto!(animal_data.pool_y, new_pool_y); copyto!(animal_data.pool_z, new_pool_z)
    return nothing
end

# Habitat-seeking moves for one species (function barrier: concrete argument types).
# Same arithmetic and the same random draws, in the same order, as the inline loop.
function _habitat_moves!(new_x, new_y, new_z, new_pool_x, new_pool_y, new_pool_z,
                         cpu_x, cpu_y, cpu_z, cpu_pool_x, cpu_pool_y, cpu_time, cpu_length,
                         cpu_alive, cpu_stay, habitat, swim_velo, disp_cap_m, maxdepth,
                         depth_res_m, depthres, lonres, latres, latmax, lonmin, cell_size,
                         sp, path_cache, cache_lock)
    @inline to_idx(x, y) = (y - 1) * lonres + x
    Threads.@threads for ind in 1:length(cpu_x)
        if cpu_alive[ind] == 1.0 && cpu_time[ind] > 0
            rng = Random.default_rng(); start_pool = (cpu_pool_x[ind], cpu_pool_y[ind])
            cur_pos = (cpu_y[ind], cpu_x[ind])
            
            len_m = cpu_length[ind] / 1000.0; swim_speed_ms = swim_velo * len_m; max_dist = swim_speed_ms * cpu_time[ind]

            # --- Realistic per-step displacement cap -----------------------
            # Without a cap, swim_speed * (weekly timestep) lets an agent cross
            # the whole basin in one step, so each step is effectively an i.i.d.
            # redraw from the capacity field and monthly snapshots look
            # identical regardless of season. We cap NET displacement to a
            # behavioural maximum (Move_Max_km_day, default 60 km/day net —
            # well below the raw cruising path length, reflecting that fish do
            # not swim in a straight line for a week). This makes movement track
            # the seasonally shifting habitat optimum rather than teleporting.
            # (move_cap_km_day and disp_cap_m are computed once by the caller)
            max_dist = min(max_dist, disp_cap_m)

            # 1. Vertical adjustment
            vertical_shift = (rand(Float32) * 10.0f0) - 5.0f0; vertical_shift = clamp(vertical_shift, -max_dist, max_dist)
            max_horizontal_dist = max(0.0, max_dist - abs(vertical_shift))
            new_z[ind] = clamp(cpu_z[ind] + vertical_shift, 1.0f0, Float32(maxdepth))
            new_pool_z[ind] = clamp(ceil(Int, new_z[ind] / depth_res_m), 1, depthres)
            if cpu_stay[ind] == 1.0f0
                max_horizontal_dist = 0.0      # resident on structure this step
            end

            if !(1 <= start_pool[1] <= lonres && 1 <= start_pool[2] <= latres)
                @warn "Relocating corrupted agent $(ind) of species $sp."
            end

            if max_horizontal_dist <= 0.0
                # stays in place horizontally
            elseif habitat[start_pool...] == 0
                res = nearest_suitable_habitat(rng, habitat, cur_pos, start_pool, max_horizontal_dist, latmax, lonmin, cell_size)
                if res !== nothing; new_y[ind], new_x[ind], new_pool_x[ind], new_pool_y[ind] = res; end
            else
                # 2. Select goal LOCALLY (gradient following within reach).
                # Restrict candidate goal cells to a window around the agent
                # sized by how far it can travel this step, and pick among them
                # weighted by habitat capacity. The agent therefore climbs the
                # local capacity gradient toward the best *reachable* habitat,
                # so as the SST-driven capacity field marches north in summer /
                # south in winter the population follows it — instead of being
                # redrawn from the global field every step.
                cell_size_m = cell_size * 111320.0            # deg -> m (latitude scale)
                reach_cells = max(1, ceil(Int, max_horizontal_dist / max(cell_size_m, 1.0)))
                sx, sy = start_pool[1], start_pool[2]
                xlo = max(1, sx - reach_cells); xhi = min(lonres, sx + reach_cells)
                ylo = max(1, sy - reach_cells); yhi = min(latres, sy + reach_cells)

                # Weighted reservoir pick over in-window cells with capacity>0.
                chosen_x = sx; chosen_y = sy; wsum = 0.0
                @inbounds for gx in xlo:xhi, gy in ylo:yhi
                    v = habitat[gx, gy]
                    v <= 0 && continue
                    # weight by capacity, mildly favouring improvement over the
                    # current cell so movement is directed up-gradient
                    w = Float64(v)
                    wsum += w
                    if rand(rng) * wsum <= w
                        chosen_x = gx; chosen_y = gy
                    end
                end
                goal_pool = (chosen_x, chosen_y)

                if goal_pool != start_pool
                    # --- MEMOIZATION CHECK (Option 2) ---
                    cache_key = (to_idx(start_pool...), to_idx(goal_pool...))
                    path = lock(cache_lock) do
                        get(path_cache, cache_key, nothing)
                    end

                    if isnothing(path)
                        path = find_path(habitat, start_pool, goal_pool)
                        if !isnothing(path)
                            lock(cache_lock) do
                                path_cache[cache_key] = path
                            end
                        end
                    end

                    # 3. Travel along the path, bounded by the capped distance.
                    if path !== nothing && length(path) > 1
                        res_lat, res_lon, res_pool_y, res_pool_x = reachable_point(rng, cur_pos, path, max_horizontal_dist, latmax, lonmin, cell_size, lonres, latres)
                        new_y[ind], new_x[ind], new_pool_y[ind], new_pool_x[ind] = res_lat, res_lon, res_pool_y, res_pool_x
                    end
                end
            end
        end
    end
    return nothing
end

# ===================================================================
# Monthly Resource Redistribution System
# ===================================================================

@kernel function move_resources_kernel!(
    new_biomass_grid,
    new_capacity_grid,
    capacities_for_month,
    total_biomass_per_sp,
    total_suitability_per_sp,
    normalized_vertical_profiles,
    total_capacity_targets
)
    lon, lat, depth_idx, res_sp = @index(Global, NTuple)

    current_total_biomass = total_biomass_per_sp[res_sp]
    total_suitability = total_suitability_per_sp[res_sp]
    
    if total_suitability > 0
        capacity_this_cell = capacities_for_month[lon, lat, res_sp]
        horizontal_proportion = capacity_this_cell / total_suitability
        vertical_proportion = normalized_vertical_profiles[depth_idx, res_sp]
        
        # 1. Redistribute the CURRENT biomass
        if current_total_biomass > 0
            column_biomass = current_total_biomass * horizontal_proportion
            final_biomass = column_biomass * vertical_proportion
            new_biomass_grid[lon, lat, depth_idx, res_sp] = final_biomass
        end
        
        # 2. Redistribute the TOTAL CARRYING CAPACITY (K) to set the new capacity grid
        total_K = total_capacity_targets[res_sp]
        if total_K > 0
            column_capacity = total_K * horizontal_proportion
            final_capacity = column_capacity * vertical_proportion
            new_capacity_grid[lon, lat, depth_idx, res_sp] = final_capacity
        end
    end
end

function move_resources!(model::MarineModel, month::Int)
    arch = model.arch
    g = model.depths.grid
    depthres = Int(g.Value[findfirst(g.Name .== "depthres")])
    lonres = Int(g.Value[findfirst(g.Name .== "lonres")])
    latres = Int(g.Value[findfirst(g.Name .== "latres")])
    max_depth = Int(g.Value[findfirst(g.Name .== "depthmax")])
    n_res = model.n_resource
    n_sp = model.n_species

    total_biomass_per_sp_cpu = reshape(sum(Array(model.resources.biomass), dims=(1,2,3)), n_res)
    capacities_for_month_cpu = Array(@view model.capacities[:, :, month, (n_sp+1):(n_sp+n_res)])
    total_suitability_per_sp_cpu = reshape(sum(capacities_for_month_cpu, dims=(1,2)), n_res)

    lonmax = g[findfirst(g.Name .== "xurcorner"), :Value][1]
    lonmin = g[findfirst(g.Name .== "xllcorner"), :Value][1]
    latmax = g[findfirst(g.Name .== "yulcorner"), :Value][1]
    latmin = g[findfirst(g.Name .== "yllcorner"), :Value][1]
    mean_lat_rad = deg2rad((latmin + latmax) / 2.0)
    km_per_deg_lat = 111.32
    km_per_deg_lon = 111.32 * cos(mean_lat_rad)
    area_km2 = abs(latmax - latmin) * km_per_deg_lat * abs(lonmax - lonmin) * km_per_deg_lon
    total_capacity_targets_cpu = Float32.(model.resource_trait.Biomass .* area_km2 .* 1e6)

    depth_res_m = max_depth / depthres
    depths_m = [(d - 0.5f0) * depth_res_m for d in 1:depthres]
    
    vertical_profiles_cpu = zeros(Float32, depthres, n_res)
    night_profs = model.depths.resource_night
    for res_sp in 1:n_res
        mu1 = night_profs[res_sp, "mu1"]; mu2 = night_profs[res_sp, "mu2"]
        sigma1 = night_profs[res_sp, "sigma1"]; sigma2 = night_profs[res_sp, "sigma2"]
        lambda1 = night_profs[res_sp, "lambda1"]
        
        profile = lambda1 .* pdf.(Normal(mu1, sigma1), depths_m) .+ (1-lambda1) .* pdf.(Normal(mu2, sigma2), depths_m)
        sum_prof = sum(profile)
        if sum_prof > 0
            vertical_profiles_cpu[:, res_sp] .= profile ./ sum_prof
        end
    end

    total_biomass_per_sp = array_type(arch)(total_biomass_per_sp_cpu)
    total_capacity_targets = array_type(arch)(total_capacity_targets_cpu)
    capacities_for_month = array_type(arch)(capacities_for_month_cpu)
    total_suitability_per_sp = array_type(arch)(total_suitability_per_sp_cpu)
    normalized_vertical_profiles = array_type(arch)(vertical_profiles_cpu)
    
    new_biomass_grid = array_type(arch)(zeros(Float32, lonres, latres, depthres, n_res))
    new_capacity_grid = array_type(arch)(zeros(Float32, lonres, latres, depthres, n_res))

    kernel_dims = (lonres, latres, depthres, Int64(n_res))
    kernel! = move_resources_kernel!(device(arch), (8, 8, 4, 1), kernel_dims)
    kernel!(new_biomass_grid, new_capacity_grid, capacities_for_month, total_biomass_per_sp, total_suitability_per_sp, normalized_vertical_profiles, total_capacity_targets)
    KernelAbstractions.synchronize(device(arch))

    model.resources.biomass .= new_biomass_grid
    model.resources.capacity .= new_capacity_grid
    # Keep resources above the sea floor, then the reef-associated prey subsidy
    # (benthic.jl): K *= 1 + sum_t prey_boost * I_t
    mask_resources_below_seafloor!(model)
    apply_prey_boost!(model)
    return nothing
end

@kernel function sum_by_column_kernel!(column_totals, biomass_grid)
    lon, lat, sp = @index(Global, NTuple)
    total = 0.0f0
    for z in 1:size(biomass_grid, 3)
        total += biomass_grid[lon, lat, z, sp]
    end
    column_totals[lon, lat, sp] = total
end

@kernel function redistribute_by_profile_kernel!(biomass_grid, column_totals, normalized_profiles)
    lon, lat, depth, sp = @index(Global, NTuple)
    total_in_column = column_totals[lon, lat, sp]
    vertical_proportion = normalized_profiles[depth, sp]
    biomass_grid[lon, lat, depth, sp] = total_in_column * vertical_proportion
end

function vertical_resource_movement!(model::MarineModel)
    arch = model.arch; g = model.depths.grid; n_res = Int(model.n_resource)
    depthres = Int(g.Value[findfirst(g.Name .== "depthres")]); lonres = Int(g.Value[findfirst(g.Name .== "lonres")]); latres = Int(g.Value[findfirst(g.Name .== "latres")])
    is_night = model.t < 360 || model.t > 1080 
    profile_source = is_night ? model.depths.resource_night : model.depths.resource_day
    max_depth = Int(g.Value[findfirst(g.Name .== "depthmax")]); depth_res_m = max_depth / depthres
    depths_m = [(d - 0.5f0) * depth_res_m for d in 1:depthres]
    
    vertical_profiles_cpu = zeros(Float32, depthres, n_res)
    for res_sp in 1:n_res
        mu1 = profile_source[res_sp, "mu1"]; mu2 = profile_source[res_sp, "mu2"]
        sigma1 = profile_source[res_sp, "sigma1"]; sigma2 = profile_source[res_sp, "sigma2"]
        lambda1 = profile_source[res_sp, "lambda1"]
        profile = lambda1 .* pdf.(Normal(mu1, sigma1), depths_m) .+ (1-lambda1) .* pdf.(Normal(mu2, sigma2), depths_m)
        sum_prof = sum(profile)
        if sum_prof > 0; vertical_profiles_cpu[:, res_sp] .= profile ./ sum_prof; end
    end

    normalized_profiles_gpu = array_type(arch)(vertical_profiles_cpu)
    column_totals_gpu = array_type(arch)(zeros(Float32, lonres, latres, n_res))
    kernel_sum = sum_by_column_kernel!(device(arch), (8, 8, 1), (lonres, latres, n_res))
    kernel_sum(column_totals_gpu, model.resources.biomass)
    kernel_redist = redistribute_by_profile_kernel!(device(arch), (8, 8, 4, 1), size(model.resources.biomass))
    kernel_redist(model.resources.biomass, column_totals_gpu, normalized_profiles_gpu)
    KernelAbstractions.synchronize(device(arch))
    mask_resources_below_seafloor!(model)
end