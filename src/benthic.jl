# ===================================================================
# Benthic Habitat / Structure Module
# ===================================================================
#
# Lets animals affiliate with bottom structure (rock / hard bottom, coral reef,
# artificial reef, oil & gas platform, shipwreck, ...) that can CHANGE THROUGH
# TIME (installation, removal, Rigs-to-Reefs conversion, new reef deployment).
#
# Inputs (all optional; files.csv rows, paths relative to the scenario dir):
#   benthic_raster  NetCDF of fractional cover (0-1, or 0-100 %) per habitat type;
#                   one 2D (lon,lat[,time]) variable per type, any lon/lat grid.
#                   `fetch_dbseabed` (seabed.jl) builds gravel / sand / mud /
#                   hard_bottom layers from the dbSEABED sediment database.
#                   Variables named *_uncertainty (or with attribute
#                   habitat_layer = 0) are ignored.
#   structures      CSV of discrete features, rasterised onto the model grid:
#                   id,type,lon,lat,height_m,influence_radius_m,complexity,
#                   install_date,removal_date,fate,reef_type,reef_height_m
#                   * install/removal dates (yyyy-mm-dd) make the habitat dynamic
#                   * fate = removed | reefed (Rigs-to-Reefs: after removal the
#                     feature persists as `reef_type`, default artificial_reef,
#                     with `reef_height_m`, default half the original height)
#   benthic_pref    CSV linking species/resources to structure types:
#                   species,structure_type,attraction,fidelity,refuge,
#                   height_band_m,min_length,max_length,prey_boost
#
# Structure "intensity" I_t(cell) in [0,1] is the fraction of a model cell that
# is type-t habitat: raster cover, combined with point features as
# 1 - exp(-sum(pi r^2 * complexity) / cell_area). Because fish densities on
# structure are typically 10-1000x those on open bottom, `attraction` is that
# DENSITY RATIO, and every mechanism follows from it consistently:
#
#   habitat capacity      K_s(cell) = K_env(cell) * (1 + sum_t a_st I_t)
#                         -> movement / placement / resource redistribution
#   association fraction  f = A / (1 + A),  A = sum_t a_st I_t   (size-specific,
#                         and only within `height_band_m` of the sea floor)
#   site fidelity         P(stay this step) = f * fidelity^(dt/1 day)
#   predation refuge      vulnerability = 1 - refuge * f   (agent-on-agent and
#                         diffuse resource predation)
#   enhanced prey         resource carrying capacity *= 1 + sum_t boost_rt I_t
#                         (in addition to resource `attraction` redistribution)
#
# All per-agent work runs in a KernelAbstractions kernel (CPU or GPU).
# ===================================================================

const BENTHIC = Ref{Any}(nothing)
const CAPACITY_BASE = Ref{Any}(nothing)     # environment-only capacities (CPU, lon,lat,12,nsp_tot)

const _DEFAULT_INFLUENCE_M = Dict(
    "platform" => 300.0, "oil_gas_platform" => 300.0, "oil_and_gas_platform" => 300.0,
    "artificial_reef" => 150.0, "coral_reef" => 200.0, "coral" => 200.0,
    "rock" => 100.0, "hard_bottom" => 100.0, "shipwreck" => 150.0,
)

mutable struct BenthicState
    types::Vector{String}
    type_index::Dict{String,Int}
    raster::Dict{String,Vector{Matrix{Float32}}}    # type -> records (lon,lat)
    raster_times::Dict{String,Vector{DateTime}}
    structures::DataFrame
    lonmin::Float64; latmin::Float64; cellsize::Float64
    lonres::Int; latres::Int
    cell_area::Matrix{Float64}
    intensity::Array{Float32,3}                       # (lon,lat,ntype) current
    intensity_dev::Any
    signature::UInt64
    prefs::DataFrame
    sp_rows::Dict{Int,Matrix{Float32}}               # focal sp -> rows x 7 (type,a,fid,ref,band,lmin,lmax)
    sp_rows_dev::Dict{Int,Any}
    attraction::Matrix{Float32}                      # (ntype, nsp_tot) capacity attraction
    prey_boost::Matrix{Float32}                      # (ntype, n_res)
    n_spec::Int; n_res::Int
    timeline_path::String
end

_parse_date(x) = (ismissing(x) || string(x) == "" || lowercase(string(x)) in ("na", "nan", "none")) ? nothing :
                 (x isa Date ? x : x isa DateTime ? Date(x) : Date(string(x)[1:min(end, 10)]))

_rget(r, k::Symbol) = k in propertynames(r) ? r[k] : missing
_getcol(df, name, default) = name in names(df) ? df[!, name] : fill(default, nrow(df))
_num(x, d) = (ismissing(x) || (x isa AbstractString && isempty(strip(x)))) ? d : Float64(x isa AbstractString ? parse(Float64, x) : x)

"""
    load_benthic(files, grid, n_spec, n_res, spec_names, res_dir) -> BenthicState or nothing
"""
function load_benthic(files::DataFrame, grid::DataFrame, n_spec::Integer, n_res::Integer,
                      spec_names::Vector{String}, res_dir::AbstractString)
    has(lbl) = any(files.File .== lbl)
    (has("structures") || has("benthic_raster")) || return nothing
    path(lbl) = files[files.File .== lbl, :Destination][1]
    g(name) = Float64(grid[grid.Name .== name, :Value][1])
    lonres = Int(g("lonres")); latres = Int(g("latres")); cs = g("cellsize")
    lonmin = g("xllcorner"); latmin = g("yulcorner") - latres * cs

    # --- point features ---------------------------------------------------------
    st = has("structures") ? CSV.read(path("structures"), DataFrame; stringtype=String) : DataFrame()
    if nrow(st) > 0
        st.type = lowercase.(strip.(string.(st.type)))
        st.install = [_parse_date(x) for x in _getcol(st, "install_date", missing)]
        st.removal = [_parse_date(x) for x in _getcol(st, "removal_date", missing)]
        st.fate = lowercase.(string.(coalesce.(_getcol(st, "fate", "removed"), "removed")))
        st.reef_type = lowercase.(string.(coalesce.(_getcol(st, "reef_type", "artificial_reef"), "artificial_reef")))
        st.height = [_num(x, 10.0) for x in _getcol(st, "height_m", missing)]
        st.reef_height = [_num(x, NaN) for x in _getcol(st, "reef_height_m", missing)]
        st.radius = [_num(r, get(_DEFAULT_INFLUENCE_M, t, 100.0)) for (r, t) in zip(_getcol(st, "influence_radius_m", missing), st.type)]
        st.complexity = [_num(x, 1.0) for x in _getcol(st, "complexity", missing)]
        st.reef_type = [rt == "" || rt == "missing" ? "artificial_reef" : rt for rt in st.reef_type]
    end

    # --- raster cover -------------------------------------------------------------
    raster = Dict{String,Vector{Matrix{Float32}}}(); rtimes = Dict{String,Vector{DateTime}}()
    if has("benthic_raster")
        lon_edges = [lonmin + (i - 1) * cs for i in 1:(lonres + 1)]
        lat_edges = [latmin + (j - 1) * cs for j in 1:(latres + 1)]
        NCDataset(path("benthic_raster")) do ds
            hr = nothing
            for vname in keys(ds)
                var = ds[vname]
                kinds = [_classify_dim(ds, d) for d in dimnames(var)]
                (:lon in kinds && :lat in kinds) || continue
                (vname in dimnames(var) || lowercase(vname) in _LON_NAMES || lowercase(vname) in _LAT_NAMES) && continue
                # non-habitat companions (e.g. dbSEABED *_uncertainty layers)
                (endswith(lowercase(vname), "_uncertainty") ||
                 string(get(var.attrib, "habitat_layer", 1)) in ("0", "false")) && continue
                if hr === nothing
                    hr = build_hregrid(coalesce.(Array(_coord_var(ds, :lon, var)), NaN),
                                       coalesce.(Array(_coord_var(ds, :lat, var)), NaN), lon_edges, lat_edges)
                end
                A = Float32.(coalesce.(Array(var), NaN32))
                tdim = findfirst(==(:time), kinds)
                recs = Matrix{Float32}[]
                nrec = tdim === nothing ? 1 : size(A, tdim)
                pct = maximum(filter(isfinite, vec(A)); init=0.0f0) > 1.5f0
                for k in 1:nrec
                    plane = tdim === nothing ? A : selectdim(A, tdim, k)
                    kk = [kinds[i] for i in eachindex(kinds) if i != tdim]
                    plane = ndims(plane) == 2 && kk[1] == :lat ? permutedims(plane) : plane
                    out = Array{Float32}(undef, lonres, latres)
                    _apply_h!(out, hr, plane)
                    out .= clamp.(map(x -> isfinite(x) ? x : 0.0f0, out) ./ (pct ? 100.0f0 : 1.0f0), 0.0f0, 1.0f0)
                    push!(recs, out)
                end
                t = lowercase(vname)
                raster[t] = recs
                rtimes[t] = tdim === nothing ? DateTime[] : _source_times(ds, vname)
            end
        end
    end

    prefs = has("benthic_pref") ? CSV.read(path("benthic_pref"), DataFrame; stringtype=String) : DataFrame(species=String[], structure_type=String[])
    if nrow(prefs) > 0
        prefs.structure_type = lowercase.(strip.(string.(prefs.structure_type)))
    end

    types = String[]
    append!(types, keys(raster))
    nrow(st) > 0 && (append!(types, st.type); append!(types, st.reef_type[st.fate .!= "removed"]))
    nrow(prefs) > 0 && append!(types, prefs.structure_type)
    types = sort(unique(types))
    tindex = Dict(t => i for (i, t) in enumerate(types))
    nt = length(types)

    cell_area = [ (cs * 111320.0 * cosd(latmin + (j - 0.5) * cs)) * (cs * 111320.0) for i in 1:lonres, j in 1:latres ]

    # --- species links -------------------------------------------------------------
    nsp_tot = n_spec + n_res
    attraction = zeros(Float32, nt, nsp_tot); boost = zeros(Float32, nt, max(n_res, 1))
    sp_rows = Dict{Int,Matrix{Float32}}()
    for s in 1:nsp_tot
        rows = nrow(prefs) > 0 ? prefs[prefs.species .== spec_names[s], :] : prefs
        mat = zeros(Float32, nrow(rows), 7)
        for (k, r) in enumerate(eachrow(rows))
            ti = tindex[r.structure_type]
            a = Float32(_num(_rget(r, :attraction), 0.0))
            attraction[ti, s] += a
            if s > n_spec
                boost[ti, s - n_spec] += Float32(_num(_rget(r, :prey_boost), 0.0))
            end
            mat[k, :] .= (ti, a, Float32(_num(_rget(r, :fidelity), 0.0)),
                          Float32(clamp(_num(_rget(r, :refuge), 0.0), 0, 1)),
                          Float32(_num(_rget(r, :height_band_m), 50.0)),
                          Float32(_num(_rget(r, :min_length), 0.0)),
                          Float32(_num(_rget(r, :max_length), 1.0e9)))
        end
        s <= n_spec && (sp_rows[s] = mat)
    end

    mkpath(joinpath(res_dir, "Structures"))
    tl = joinpath(res_dir, "Structures", "structure_timeline.csv")
    open(tl, "w") do io; println(io, "date,type,n_features_active,mean_intensity,cells_with_structure"); end

    b = BenthicState(types, tindex, raster, rtimes, st, lonmin, latmin, cs, lonres, latres, cell_area,
                     zeros(Float32, lonres, latres, max(nt, 1)), nothing, UInt64(0), prefs, sp_rows,
                     Dict{Int,Any}(), attraction, boost, Int(n_spec), Int(n_res), tl)
    @info "Benthic habitat: $(nt) structure type(s) [$(join(types, ", "))], $(nrow(st)) point feature(s), $(length(raster)) raster layer(s)."
    return b
end

# Which state each feature is in on `date`: (type, height) or nothing.
function _feature_state(b::BenthicState, k::Int, date::Date)
    st = b.structures
    inst = st.install[k]; rem = st.removal[k]
    (inst !== nothing && date < inst) && return nothing
    if rem === nothing || date < rem
        return (st.type[k], st.height[k])
    end
    if st.fate[k] in ("reefed", "rigs_to_reefs", "toppled", "partial_removal", "reef")
        h = isfinite(st.reef_height[k]) ? st.reef_height[k] : 0.5 * st.height[k]
        return (st.reef_type[k], h)
    end
    return nothing
end

function _raster_record(b::BenthicState, t::String, date::Date)
    recs = b.raster[t]; ts = b.raster_times[t]
    (isempty(ts) || length(recs) == 1) && return recs[1]
    # Habitat states change as steps: use the most recent record on or before
    # `date` (the first record before the series starts).
    k = clamp(searchsortedlast(ts, DateTime(date)), 1, length(recs))
    return recs[k]
end

"""
    update_benthic!(model, date; force=false) -> Bool

Recompute structure intensity when the set of active features (or the raster
record) changes on `date`. When it changes: uploads intensity to the device,
recomposes habitat capacities, re-applies resource redistribution / prey boost,
and appends to results/Structures/structure_timeline.csv. Returns true if changed.
"""
function update_benthic!(model, date::Date; force::Bool=false)
    b = BENTHIC[]
    b === nothing && return false
    changed, counts = refresh_benthic!(b, model.arch, date; force=force)
    changed || return false
    if model.iteration > 0
        compose_capacities!(model)
        if any(!iszero, b.attraction[:, (b.n_spec+1):end]) || any(!iszero, b.prey_boost)
            move_resources!(model, model.environment.ts)
        end
        @info "Benthic habitat changed on $date: active features by type $(counts)."
    end
    return true
end

"Recompute intensity for `date`; returns (changed::Bool, active-feature counts by type)."
function refresh_benthic!(b::BenthicState, arch, date::Date; force::Bool=false)
    st = b.structures
    states = [nrow(st) > 0 ? _feature_state(b, k, date) : nothing for k in 1:nrow(st)]
    rkeys = [(t, isempty(b.raster_times[t]) ? 0 : hash(_raster_record(b, t, date))) for t in sort(collect(keys(b.raster)))]
    sig = hash((states, rkeys))
    (!force && sig == b.signature) && return (false, Dict{String,Int}())
    b.signature = sig

    nt = length(b.types)
    I = zeros(Float32, b.lonres, b.latres, max(nt, 1))
    # raster cover
    for (t, _) in b.raster
        I[:, :, b.type_index[t]] .= _raster_record(b, t, date)
    end
    # point features -> saturating area fraction, combined with raster cover
    load = zeros(Float64, b.lonres, b.latres, max(nt, 1))
    counts = Dict{String,Int}()
    for (k, s) in enumerate(states)
        s === nothing && continue
        t, h = s
        i = floor(Int, (st.lon[k] - b.lonmin) / b.cellsize) + 1
        j = floor(Int, (st.lat[k] - b.latmin) / b.cellsize) + 1
        (1 <= i <= b.lonres && 1 <= j <= b.latres) || continue
        r = st.radius[k] * (st.type[k] == t ? 1.0 : clamp(h / max(st.height[k], 1e-3), 0.25, 1.0))
        load[i, j, b.type_index[t]] += pi * r^2 * st.complexity[k]
        counts[t] = get(counts, t, 0) + 1
    end
    @inbounds for t in 1:nt, j in 1:b.latres, i in 1:b.lonres
        p = 1.0 - exp(-load[i, j, t] / b.cell_area[i, j])
        I[i, j, t] = Float32(1.0 - (1.0 - I[i, j, t]) * (1.0 - p))
    end
    b.intensity = I
    b.intensity_dev = array_type(arch)(I)
    for (s, mat) in b.sp_rows
        b.sp_rows_dev[s] = array_type(arch)(mat)
    end

    open(b.timeline_path, "a") do io
        for (t, ti) in b.type_index
            sl = view(I, :, :, ti)
            println(io, "$(date),$(t),$(get(counts, t, 0)),$(Float32(mean(sl))),$(count(>(0.001f0), sl))")
        end
    end
    return (true, counts)
end

"(lon,lat,nsp_tot) capacity multiplier 1 + sum_t attraction * I_t (all ones if no benthic module)."
function structure_multiplier(nx, ny, nsp_tot)
    b = BENTHIC[]
    M = ones(Float32, nx, ny, nsp_tot)
    b === nothing && return M
    nt = length(b.types)
    @inbounds for s in 1:min(nsp_tot, size(b.attraction, 2)), t in 1:nt
        a = b.attraction[t, s]
        a == 0 && continue
        for j in 1:ny, i in 1:nx
            M[i, j, s] += a * b.intensity[i, j, t]
        end
    end
    M .= max.(M, 0.0f0)
    return M
end

"Environment-only capacity array on the host (initialised from model.capacities on first use)."
function capacity_base!(model)
    if CAPACITY_BASE[] === nothing || size(CAPACITY_BASE[]) != size(model.capacities)
        CAPACITY_BASE[] = Array{Float32,4}(Array(model.capacities))
    end
    return CAPACITY_BASE[]
end

"""
    compose_capacities!(model)

model.capacities = environment-only base capacity x benthic structure multiplier.
Every environment path (legacy NetCDF, ASC, 3D ocean forcing) writes the BASE and
calls this, so structure effects are applied exactly once and stay current as
features are added or removed.
"""
function compose_capacities!(model)
    base = capacity_base!(model)
    nx, ny, nm, ns = size(base)
    M = structure_multiplier(nx, ny, ns)
    out = base .* reshape(M, nx, ny, 1, ns)
    copyto!(model.capacities, array_type(model.arch)(out))
    return nothing
end

"Host-side composition used during setup (before a MarineModel exists)."
function compose_capacities_host(base::Array{Float32,4})
    nx, ny, nm, ns = size(base)
    return base .* reshape(structure_multiplier(nx, ny, ns), nx, ny, 1, ns)
end

"Multiply resource carrying capacity by 1 + sum_t prey_boost * I_t (called after move_resources!)."
function apply_prey_boost!(model)
    b = BENTHIC[]
    (b === nothing || !any(!iszero, b.prey_boost)) && return nothing
    nx, ny = b.lonres, b.latres
    nres = size(model.resources.capacity, 4)
    F = ones(Float32, nx, ny, nres)
    @inbounds for r in 1:min(nres, size(b.prey_boost, 2)), t in 1:length(b.types)
        k = b.prey_boost[t, r]
        k == 0 && continue
        F[:, :, r] .+= k .* view(b.intensity, :, :, t)
    end
    model.resources.capacity .*= array_type(model.arch)(reshape(F, nx, ny, 1, nres))
    return nothing
end

# -------------------------------------------------------------------
# Per-agent affiliation kernel
# -------------------------------------------------------------------

@kernel function benthic_affiliation_kernel!(
    struct_assoc, vulnerability, stay_flag, residence,
    alive, pool_x, pool_y, z, length_arr,
    intensity, rows, n_rows::Int32, bathy, has_bathy::Bool,
    rand_vals, step_days::Float32
)
    i = @index(Global)
    @inbounds if i <= length(alive) && alive[i] == 1.0f0
        px = pool_x[i]; py = pool_y[i]
        A = 0.0f0; refw = 0.0f0; fidw = 0.0f0
        if 1 <= px <= size(intensity, 1) && 1 <= py <= size(intensity, 2)
            L = length_arr[i]
            bottom = has_bathy ? bathy[px, py] : 0.0f0
            for r in 1:n_rows
                t = unsafe_trunc(Int32, rows[r, 1])
                a = rows[r, 2]
                if a > 0.0f0 && L >= rows[r, 6] && L <= rows[r, 7] && 1 <= t <= size(intensity, 3)
                    near_bottom = !has_bathy || bottom <= 0.0f0 || (bottom - z[i]) <= rows[r, 5]
                    if near_bottom
                        At = a * intensity[px, py, t]
                        A += At
                        refw += At * rows[r, 4]
                        fidw += At * rows[r, 3]
                    end
                end
            end
        end
        f = A / (1.0f0 + A)
        refuge = A > 0.0f0 ? refw / A : 0.0f0
        fid = A > 0.0f0 ? fidw / A : 0.0f0
        struct_assoc[i] = f
        vulnerability[i] = 1.0f0 - refuge * f
        p_stay = f * (fid > 0.0f0 ? fid^step_days : 0.0f0)
        stay = rand_vals[i] < p_stay
        stay_flag[i] = stay ? 1.0f0 : 0.0f0
        residence[i] = stay ? residence[i] + step_days : 0.0f0
    end
end

"""
    benthic_affiliation!(model, sp)

Update per-agent structure association, predation vulnerability, site-fidelity
stay flags and residence time for species `sp`. No-op (vulnerability = 1, no
stays) when the benthic module is off or the species has no structure links.
"""
function benthic_affiliation!(model, sp::Int)
    data = model.individuals.animals[sp].data
    b = BENTHIC[]
    if b === nothing || !haskey(b.sp_rows, sp) || size(b.sp_rows[sp], 1) == 0 || b.intensity_dev === nothing
        data.vulnerability .= 1.0f0; data.stay_flag .= 0.0f0; data.struct_assoc .= 0.0f0
        return nothing
    end
    arch = model.arch
    bathy, has_bathy = bathymetry_device(model)
    n = length(data.x)
    rv = array_type(arch)(rand(Float32, n))
    k! = benthic_affiliation_kernel!(device(arch), 256, (n,))
    k!(data.struct_assoc, data.vulnerability, data.stay_flag, data.residence,
       data.alive, data.pool_x, data.pool_y, data.z, data.length,
       b.intensity_dev, b.sp_rows_dev[sp], Int32(size(b.sp_rows[sp], 1)), bathy, has_bathy,
       rv, Float32(model.dt / 1440.0))
    KernelAbstractions.synchronize(device(arch))
    return nothing
end

# -------------------------------------------------------------------
# Keep resource biomass / capacity inside the wet water column
# -------------------------------------------------------------------
const _WET_MASK = Ref{Any}(nothing)

"""
    mask_resources_below_seafloor!(model)

Resource vertical profiles are prescribed in absolute depth; in shallow cells
part of each profile falls below the sea floor where no agent can feed. When
bathymetry is available this moves that biomass (and carrying capacity) into
the wet layers of the same column (column totals preserved). Device broadcast.
"""
function mask_resources_below_seafloor!(model)
    B = bathymetry_depth_cpu(model)
    B === nothing && return nothing
    nx, ny, nz, _ = size(model.resources.biomass)
    size(B) == (nx, ny) || return nothing
    c = _WET_MASK[]
    if c === nothing || c[1] !== B
        grid = model.depths.grid
        dz = Float32(grid[grid.Name .== "depthmax", :Value][1]) / nz
        M = zeros(Float32, nx, ny, nz)
        @inbounds for k in 1:nz, j in 1:ny, i in 1:nx
            top = (k - 1) * dz
            M[i, j, k] = (B[i, j] <= 0 || top < B[i, j]) ? 1.0f0 : 0.0f0
        end
        c = (B, array_type(model.arch)(reshape(M, nx, ny, nz, 1)))
        _WET_MASK[] = c
    end
    mask = c[2]
    for A in (model.resources.biomass, model.resources.capacity)
        tot = sum(A; dims=3)
        A .*= mask
        wet = sum(A; dims=3)
        A .*= ifelse.(wet .> 0, tot ./ max.(wet, 1.0f-20), 1.0f0)
    end
    return nothing
end
