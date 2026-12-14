# ===================================================================
# 3D, Date-Indexed NetCDF Ocean Forcing (temperature, salinity, O2, currents, ...)
# ===================================================================
#
# Activated by a files.csv row  File == "ocean_forcing"  pointing at a small CSV
# that maps model ("canonical") variable names onto variables in one or more
# NetCDF files:
#
#   variable,file,nc_var,type,scale,offset
#   temp,ocean_forcing_2019.nc,thetao,3d,1,0
#   u,ocean_forcing_2019.nc,uo,3d,1,0
#   temp-bottom,ocean_forcing_2019.nc,tob,2d,1,0
#   bathymetry,ocean_forcing_2019.nc,deptho,static,1,0
#
# * `file` is relative to the scenario directory and may be a glob pattern
#   (e.g. `hycom/hycom_*.nc`) to concatenate a time series split across files.
# * `type` is optional: 3d (lon,lat,depth[,time]), 2d (lon,lat[,time]) or static
#   (lon,lat). It is inferred from the variable's dimensions if left blank.
# * `scale`/`offset` are optional unit conversions applied after reading
#   (value * scale + offset), e.g. O2 mol m-3 -> mg L-1 uses scale = 32.
#
# Any time cadence works (hourly, daily, monthly, climatology). Each step the
# record(s) bracketing the model date are selected (nearest or linear blend,
# params.csv `ocean_time_interp`), and dates outside the file's range re-use the
# same calendar day of the nearest available year (so a one-year file can drive
# a multi-year run). Source grids (regular 1D lon/lat, descending latitudes,
# 0-360 longitudes, or curvilinear 2D lon/lat) and native depth levels are
# regridded ONCE at load to the model grid (grid.csv) with NaN-aware box
# averaging / bilinear (horizontal) and layer-averaging / linear (vertical)
# weights, so every kernel keeps reading fixed-shape device arrays.
#
# What lands in `model.environment.data` (device arrays, CPU or GPU):
#   "temp"         (lon,lat,depth,12)  current record written to the calendar-month
#                                      slice -> energetics (individual_temp!) unchanged
#   "<var>"        (lon,lat,depth)     every other 3D variable (salt, u, v, w, o2, ...)
#   "<var>-surf"   (lon,lat)           derived surface layer of each 3D variable
#   "<var>-bottom" (lon,lat)           derived value in the deepest wet layer (unless
#                                      supplied explicitly, e.g. MOM6 `tob`)
#   "<2d var>"     (lon,lat)           explicit 2D fields
#   "bathymetry"   (lon,lat)           positive depth (m); land = 0
#
# Habitat capacity (envi_pref.csv) can reference ANY of the 2D names above, plus
# the aliases in `ocean_var_alias()` (e.g. "salinity" -> "salt-surf"). Capacity
# is recomputed whenever the dominant forcing record changes and then composed
# with the benthic structure multiplier (benthic.jl) via `compose_capacities!`.
# ===================================================================

const OCEAN_FORCING = Ref{Any}(nothing)

const _LON_NAMES   = ("lon", "longitude", "x", "xh", "xq", "nav_lon", "lon_rho", "glamt", "geolon")
const _LAT_NAMES   = ("lat", "latitude", "y", "yh", "yq", "nav_lat", "lat_rho", "gphit", "geolat")
const _DEPTH_NAMES = ("depth", "z", "z_l", "zl", "lev", "level", "deptht", "depthu", "depthv", "st_ocean", "s_rho")
const _TIME_NAMES  = ("time", "time_counter", "t", "mt", "ocean_time", "valid_time")

"Pref-variable aliases accepted in envi_pref.csv for the 3D ocean forcing path."
function ocean_var_alias()
    Dict(
        "sst" => "temp-surf", "tos" => "temp-surf", "temp_surf" => "temp-surf",
        "sbt" => "temp-bottom", "tob" => "temp-bottom", "temp_bottom" => "temp-bottom", "temp-bot" => "temp-bottom",
        "salinity" => "salt-surf", "sss" => "salt-surf", "sos" => "salt-surf", "sal-surf" => "salt-surf",
        "sob" => "salt-bottom", "sal-bottom" => "salt-bottom",
        "btm_o2" => "o2-bottom", "do-bottom" => "o2-bottom", "oxygen-bottom" => "o2-bottom",
        "depth" => "bathymetry", "deptho" => "bathymetry", "bathy" => "bathymetry",
    )
end

# -------------------------------------------------------------------
# Regridding weights
# -------------------------------------------------------------------

# Sparse (CSR-style) horizontal weights: model cell c draws from source points
# idx[ptr[c]:ptr[c+1]-1] (linear indices into the source lon x lat plane).
struct HRegrid
    ptr::Vector{Int}
    idx::Vector{Int}
    w::Vector{Float32}
    nsrc::Tuple{Int,Int}
end

# Vertical weights: model layer k draws from source levels idx[ptr[k]:ptr[k+1]-1].
struct VRegrid
    ptr::Vector{Int}
    idx::Vector{Int}
    w::Vector{Float32}
end

_wrap180(l) = ((l + 180.0) % 360.0 + 360.0) % 360.0 - 180.0

"""
    build_hregrid(src_lon, src_lat, lon_edges, lat_edges)

Weights mapping a source grid (1D vectors or 2D curvilinear matrices) onto the
model cells bounded by `lon_edges` (lonres+1) and `lat_edges` (latres+1).
Model cells containing >= 1 source point get an equal-weight box average
(conservative-like when the source is finer); otherwise bilinear (1D sources)
or nearest-neighbour (2D sources) weights are used.
"""
function build_hregrid(src_lon::AbstractArray, src_lat::AbstractArray,
                       lon_edges::Vector{Float64}, lat_edges::Vector{Float64})
    nx = length(lon_edges) - 1; ny = length(lat_edges) - 1
    model_west = lon_edges[1]
    # Bring source longitudes into the same convention as the model grid.
    adj(l) = model_west < 0 || model_west >= 180 ? _wrap180(Float64(l)) : mod(Float64(l), 360.0)

    if ndims(src_lon) == 1 && ndims(src_lat) == 1
        slon = adj.(src_lon); slat = Float64.(src_lat)
        nsx, nsy = length(slon), length(slat)
        px = sortperm(slon); py = sortperm(slat)
        lon_s = slon[px]; lat_s = slat[py]
        lin(i, j) = px[i] + (py[j] - 1) * nsx            # sorted (i,j) -> original linear index

        ptr = Int[1]; idx = Int[]; w = Float32[]
        for j in 1:ny, i in 1:nx
            x0, x1 = lon_edges[i], lon_edges[i+1]; y0, y1 = lat_edges[j], lat_edges[j+1]
            ia = searchsortedfirst(lon_s, x0); ib = searchsortedlast(lon_s, x1 - 1e-12)
            ja = searchsortedfirst(lat_s, y0); jb = searchsortedlast(lat_s, y1 - 1e-12)
            n = 0
            if ia <= ib && ja <= jb
                cnt = (ib - ia + 1) * (jb - ja + 1)
                for jj in ja:jb, ii in ia:ib
                    push!(idx, lin(ii, jj)); push!(w, 1.0f0 / cnt); n += 1
                end
            else
                xc = 0.5 * (x0 + x1); yc = 0.5 * (y0 + y1)
                if lon_s[1] <= xc <= lon_s[end] && lat_s[1] <= yc <= lat_s[end]
                    i0 = clamp(searchsortedlast(lon_s, xc), 1, max(1, nsx - 1)); i1 = min(i0 + 1, nsx)
                    j0 = clamp(searchsortedlast(lat_s, yc), 1, max(1, nsy - 1)); j1 = min(j0 + 1, nsy)
                    fx = i1 == i0 ? 0.0 : (xc - lon_s[i0]) / (lon_s[i1] - lon_s[i0])
                    fy = j1 == j0 ? 0.0 : (yc - lat_s[j0]) / (lat_s[j1] - lat_s[j0])
                    for (ii, jj, ww) in ((i0, j0, (1 - fx) * (1 - fy)), (i1, j0, fx * (1 - fy)),
                                         (i0, j1, (1 - fx) * fy), (i1, j1, fx * fy))
                        ww > 0 && (push!(idx, lin(ii, jj)); push!(w, Float32(ww)); n += 1)
                    end
                end
            end
            push!(ptr, ptr[end] + n)
        end
        return HRegrid(ptr, idx, w, (nsx, nsy))
    else
        # Curvilinear source: bin source points into model cells; empty cells take
        # the nearest source point (KD-tree) if it lies within ~1 model cell.
        slon = adj.(vec(src_lon)); slat = Float64.(vec(src_lat))
        nsx, nsy = size(src_lon)
        cs_x = (lon_edges[end] - lon_edges[1]) / nx; cs_y = (lat_edges[end] - lat_edges[1]) / ny
        bins = [Int[] for _ in 1:(nx * ny)]
        for k in eachindex(slon)
            i = floor(Int, (slon[k] - lon_edges[1]) / cs_x) + 1
            j = floor(Int, (slat[k] - lat_edges[1]) / cs_y) + 1
            (1 <= i <= nx && 1 <= j <= ny) && push!(bins[i + (j - 1) * nx], k)
        end
        tree = KDTree(permutedims(hcat(slon, slat)))
        ptr = Int[1]; idx = Int[]; w = Float32[]
        for j in 1:ny, i in 1:nx
            b = bins[i + (j - 1) * nx]
            if !isempty(b)
                append!(idx, b); append!(w, fill(1.0f0 / length(b), length(b)))
                push!(ptr, ptr[end] + length(b))
            else
                xc = lon_edges[1] + (i - 0.5) * cs_x; yc = lat_edges[1] + (j - 0.5) * cs_y
                k, d = nn(tree, [xc, yc])
                if d <= 1.5 * max(cs_x, cs_y)
                    push!(idx, k); push!(w, 1.0f0); push!(ptr, ptr[end] + 1)
                else
                    push!(ptr, ptr[end])
                end
            end
        end
        return HRegrid(ptr, idx, w, (nsx, nsy))
    end
end

"""
    build_vregrid(src_z, layer_edges)

Weights mapping source depth levels (positive down; sign is normalised) onto
model layers bounded by `layer_edges` (depthres+1). Layers containing source
levels are averaged; otherwise the layer centre is linearly interpolated.
"""
function build_vregrid(src_z::AbstractVector, layer_edges::Vector{Float64})
    z = abs.(Float64.(src_z)); p = sortperm(z); zs = z[p]; nz = length(zs)
    ptr = Int[1]; idx = Int[]; w = Float32[]
    for k in 1:(length(layer_edges) - 1)
        top, bot = layer_edges[k], layer_edges[k+1]
        inside = findall(zz -> top <= zz < bot, zs)
        if !isempty(inside)
            for q in inside; push!(idx, p[q]); push!(w, 1.0f0 / length(inside)); end
            push!(ptr, ptr[end] + length(inside))
        else
            zc = 0.5 * (top + bot)
            if zc <= zs[1] || nz == 1
                push!(idx, p[1]); push!(w, 1.0f0); push!(ptr, ptr[end] + 1)
            elseif zc >= zs[end]
                push!(idx, p[end]); push!(w, 1.0f0); push!(ptr, ptr[end] + 1)
            else
                q0 = searchsortedlast(zs, zc); q1 = q0 + 1
                f = (zc - zs[q0]) / (zs[q1] - zs[q0])
                push!(idx, p[q0]); push!(w, Float32(1 - f)); push!(idx, p[q1]); push!(w, Float32(f))
                push!(ptr, ptr[end] + 2)
            end
        end
    end
    return VRegrid(ptr, idx, w)
end

# NaN-aware application of horizontal weights to one (nsx, nsy) plane.
function _apply_h!(out::AbstractMatrix{Float32}, hr::HRegrid, plane::AbstractMatrix)
    nx, ny = size(out)
    @inbounds for c in 1:(nx * ny)
        s = 0.0; ws = 0.0
        for q in hr.ptr[c]:(hr.ptr[c+1] - 1)
            v = plane[hr.idx[q]]
            if v isa Number && isfinite(v)
                s += hr.w[q] * v; ws += hr.w[q]
            end
        end
        out[c] = ws > 0 ? Float32(s / ws) : NaN32
    end
    return out
end

# Regrid a source (nsx,nsy,nsz) block to model (nx,ny,nz): horizontal, then vertical.
function _regrid3d(src::AbstractArray{<:Any,3}, hr::HRegrid, vr::VRegrid, nx, ny, nz)
    nsz = size(src, 3)
    tmp = Array{Float32}(undef, nx, ny, nsz)
    for k in 1:nsz
        _apply_h!(view(tmp, :, :, k), hr, view(src, :, :, k))
    end
    out = fill(NaN32, nx, ny, nz)
    @inbounds for k in 1:nz, j in 1:ny, i in 1:nx
        s = 0.0; ws = 0.0
        for q in vr.ptr[k]:(vr.ptr[k+1] - 1)
            v = tmp[i, j, vr.idx[q]]
            if isfinite(v); s += vr.w[q] * v; ws += vr.w[q]; end
        end
        out[i, j, k] = ws > 0 ? Float32(s / ws) : NaN32
    end
    return out
end

# -------------------------------------------------------------------
# Source description and the forcing object
# -------------------------------------------------------------------

mutable struct OceanSource          # one (possibly multi-file) NetCDF time series
    files::Vector{String}
    times::Vector{DateTime}         # concatenated, sorted
    rec_file::Vector{Int}           # record -> file index
    rec_local::Vector{Int}          # record -> time index inside that file
    hr::Union{Nothing,HRegrid}
    vr::Dict{String,VRegrid}        # keyed by depth-dimension name
end

mutable struct OceanVar
    canonical::String
    source::OceanSource
    ncname::String
    kind::Symbol                    # :d3, :d2, :static
    scale::Float32
    offset::Float32
end

mutable struct OceanForcing
    vars::Dict{String,OceanVar}
    lonres::Int; latres::Int; depthres::Int
    lon_edges::Vector{Float64}; lat_edges::Vector{Float64}; layer_edges::Vector{Float64}
    time_interp::Symbol             # :nearest or :linear
    cache::Dict{Tuple{String,Int},Array{Float32}}   # (var, record) -> regridded record
    cache_order::Vector{Tuple{String,Int}}
    cache_max::Int
    static::Dict{String,Matrix{Float32}}
    bathymetry::Union{Nothing,Matrix{Float32}}      # positive depth, 0 = land
    device_r0::Dict{String,Any}     # var -> device array for bracketing record 0
    device_r1::Dict{String,Any}
    loaded_pair::Dict{String,Tuple{Int,Int}}
    dominant_record::Int
    last_capacity_key::Any
    current_cpu::Dict{String,Array{Float32}}        # host copy of current blended fields
end

function _classify_dim(ds, dname::AbstractString)
    l = lowercase(dname)
    l in _TIME_NAMES && return :time
    l in _DEPTH_NAMES && return :depth
    l in _LON_NAMES && return :lon
    l in _LAT_NAMES && return :lat
    if haskey(ds, dname)
        at = ds[dname].attrib
        ax = uppercase(string(get(at, "axis", "")))
        ax == "T" && return :time; ax == "Z" && return :depth
        ax == "X" && return :lon;  ax == "Y" && return :lat
        u = lowercase(string(get(at, "units", "")))
        occursin("since", u) && return :time
        occursin("east", u) && return :lon
        occursin("north", u) && return :lat
        haskey(at, "positive") && return :depth
    end
    startswith(l, "lon") && return :lon
    startswith(l, "lat") && return :lat
    startswith(l, "dep") && return :depth
    return :other
end

_to_datetime(t::DateTime) = t
_to_datetime(t::Date) = DateTime(t)
_to_datetime(t) = DateTime(Dates.year(t), Dates.month(t), Dates.day(t), Dates.hour(t), Dates.minute(t), Dates.second(t))

function _coord_var(ds, kind::Symbol, v)
    for d in dimnames(v)
        _classify_dim(ds, d) == kind && haskey(ds, d) && return ds[d]
    end
    names = kind == :lon ? _LON_NAMES : kind == :lat ? _LAT_NAMES : kind == :depth ? _DEPTH_NAMES : _TIME_NAMES
    for k in keys(ds)
        lowercase(k) in names && return ds[k]
    end
    return nothing
end

function _source_times(ds, ncvar)
    tv = _coord_var(ds, :time, ds[ncvar])
    tv === nothing && return DateTime[]
    raw = tv[:]
    return [_to_datetime(t) for t in raw if !ismissing(t)]
end

function _open_source(paths::Vector{String}, ncvar::String, f::OceanForcing)
    times = DateTime[]; rf = Int[]; rl = Int[]; hr = nothing
    for (fi, p) in enumerate(paths)
        NCDataset(p) do ds
            haskey(ds, ncvar) || error("Variable '$ncvar' not found in $p (has: $(join(keys(ds), ", ")))")
            ts = _source_times(ds, ncvar)
            for (k, t) in enumerate(ts); push!(times, t); push!(rf, fi); push!(rl, k); end
            if hr === nothing
                lonv = _coord_var(ds, :lon, ds[ncvar]); latv = _coord_var(ds, :lat, ds[ncvar])
                (lonv === nothing || latv === nothing) && error("Could not find lon/lat coordinates for '$ncvar' in $p")
                hr = build_hregrid(coalesce.(Array(lonv), NaN), coalesce.(Array(latv), NaN), f.lon_edges, f.lat_edges)
            end
        end
    end
    p = sortperm(times)
    return OceanSource(paths, times[p], rf[p], rl[p], hr, Dict{String,VRegrid}())
end

_resolve_glob(pattern::AbstractString) = begin
    dir, pat = dirname(pattern), basename(pattern)
    if occursin('*', pat) || occursin('?', pat)
        rx = Regex("^" * replace(replace(replace(pat, "." => "\\."), "*" => ".*"), "?" => ".") * "\$")
        isdir(dir) || error("Directory for ocean forcing pattern not found: $dir")
        sort([joinpath(dir, fn) for fn in readdir(dir) if occursin(rx, fn)])
    else
        [pattern]
    end
end

"""
    load_ocean_forcing(config_csv, grid; base_dir="", time_interp=:nearest) -> OceanForcing

Parse the ocean-forcing mapping CSV, open every referenced NetCDF file, read the
time axes, and precompute horizontal/vertical regridding weights for the model
grid described by `grid` (grid.csv DataFrame).
"""
function load_ocean_forcing(config_csv::AbstractString, grid::DataFrame; base_dir::AbstractString="",
                            time_interp::Symbol=:nearest, cache_max::Int=64)
    g(name) = Float64(grid[grid.Name .== name, :Value][1])
    lonres = Int(g("lonres")); latres = Int(g("latres")); depthres = Int(g("depthres"))
    cs = g("cellsize"); lonmin = g("xllcorner"); latmax = g("yulcorner"); latmin = latmax - latres * cs
    maxdepth = g("depthmax")
    lon_edges = [lonmin + (i - 1) * cs for i in 1:(lonres + 1)]
    lat_edges = [latmin + (j - 1) * cs for j in 1:(latres + 1)]
    layer_edges = [(k - 1) * maxdepth / depthres for k in 1:(depthres + 1)]

    f = OceanForcing(Dict{String,OceanVar}(), lonres, latres, depthres, lon_edges, lat_edges, layer_edges,
                     time_interp, Dict{Tuple{String,Int},Array{Float32}}(), Tuple{String,Int}[], cache_max,
                     Dict{String,Matrix{Float32}}(), nothing, Dict{String,Any}(), Dict{String,Any}(),
                     Dict{String,Tuple{Int,Int}}(), 0, nothing, Dict{String,Array{Float32}}())

    cfg = CSV.read(config_csv, DataFrame; stringtype=String)
    colnames = lowercase.(string.(names(cfg)))
    col(r, name, default) = (i = findfirst(==(name), colnames)) === nothing ? default :
                            (ismissing(r[i]) || string(r[i]) == "" ? default : r[i])
    sources = Dict{Tuple{String,String},OceanSource}()   # (file pattern, ncvar) share time axes per pattern

    for r in eachrow(cfg)
        canon = lowercase(strip(string(col(r, "variable", ""))))
        isempty(canon) && continue
        fpat = string(col(r, "file", ""))
        ncvar = string(col(r, "nc_var", canon))
        full = isabspath(fpat) || isempty(base_dir) ? fpat : joinpath(base_dir, fpat)
        full = forcing_path(full)        # one-year default when the full record is absent
        paths = _resolve_glob(full)
        isempty(paths) && error("Ocean forcing: no files match '$full' (variable $canon)")
        src = get!(sources, (full, ncvar)) do
            _open_source(paths, ncvar, f)
        end
        kind_s = lowercase(string(col(r, "type", "")))
        kind = kind_s == "3d" ? :d3 : kind_s == "2d" ? :d2 : kind_s == "static" ? :static : :auto
        if kind == :auto
            NCDataset(paths[1]) do ds
                dk = [_classify_dim(ds, d) for d in dimnames(ds[ncvar])]
                kind = (:depth in dk) ? :d3 : (:time in dk ? :d2 : :static)
            end
        end
        sc = Float32(parse(Float64, string(col(r, "scale", 1.0))))
        of = Float32(parse(Float64, string(col(r, "offset", 0.0))))
        f.vars[canon] = OceanVar(canon, src, ncvar, kind, sc, of)
        @info "Ocean forcing: '$canon' <- $(ncvar) [$kind] from $(length(paths)) file(s), $(length(src.times)) record(s)" *
              (isempty(src.times) ? "" : " $(first(src.times)) .. $(last(src.times))")
    end

    # Static layers (bathymetry etc.) are regridded once.
    for (name, v) in f.vars
        v.kind == :static || continue
        f.static[name] = _read_regridded(f, v, 1)[:, :, 1]
    end
    if haskey(f.static, "bathymetry")
        f.bathymetry = _normalise_bathymetry(f.static["bathymetry"])
        f.static["bathymetry"] = f.bathymetry
    end
    return f
end

# Bathymetry as positive depth with land = 0 (auto-detects elevation polarity).
function _normalise_bathymetry(b::AbstractMatrix)
    vals = filter(isfinite, vec(b))
    isempty(vals) && return zeros(Float32, size(b))
    neg = median(vals) < 0
    out = similar(b, Float32)
    @inbounds for i in eachindex(b)
        v = b[i]
        out[i] = !isfinite(v) ? 0.0f0 : (neg ? max(0.0f0, -Float32(v)) : max(0.0f0, Float32(v)))
    end
    return out
end

# Read record `rec` of variable `v` from disk and regrid to the model grid.
# Returns (lonres, latres, depthres) for 3D variables, (lonres, latres, 1) otherwise.
function _read_regridded(f::OceanForcing, v::OceanVar, rec::Int)
    src = v.source
    fi = isempty(src.rec_file) ? 1 : src.rec_file[rec]
    li = isempty(src.rec_local) ? 1 : src.rec_local[rec]
    NCDataset(src.files[fi]) do ds
        var = ds[v.ncname]
        dn = collect(dimnames(var))
        kinds = [_classify_dim(ds, d) for d in dn]
        inds = Any[k == :time ? li : Colon() for k in kinds]
        raw = var[inds...]                         # CF scale/offset/fill decoded by NCDatasets
        kept = [kinds[i] for i in eachindex(kinds) if kinds[i] != :time]
        A = Float32.(coalesce.(raw, NaN32))
        # Reorder to (lon, lat[, depth]); curvilinear (x,y) dims are treated as lon/lat order.
        order = Int[]
        for want in (:lon, :lat, :depth)
            p = findfirst(==(want), kept); p === nothing || push!(order, p)
        end
        for (i, k) in enumerate(kept)             # unknown dims (e.g. "xh" not named) keep order
            i in order || push!(order, i)
        end
        A = ndims(A) > 1 ? permutedims(A, order) : A
        A = v.scale == 1 && v.offset == 0 ? A : A .* v.scale .+ v.offset
        if v.kind == :d3 && ndims(A) == 3
            dname = dn[findfirst(==(:depth), kinds)]
            vr = get!(src.vr, dname) do
                build_vregrid(coalesce.(Array(ds[dname]), NaN), f.layer_edges)
            end
            return _regrid3d(A, src.hr, vr, f.lonres, f.latres, f.depthres)
        else
            A2 = ndims(A) == 2 ? A : reshape(A, size(A, 1), size(A, 2))
            out = Array{Float32}(undef, f.lonres, f.latres)
            _apply_h!(out, src.hr, A2)
            return reshape(out, f.lonres, f.latres, 1)
        end
    end
end

"""
    fill_coastal!(A, wet; passes=25)

Fill NaN values in wet model cells (e.g. nearshore cells that the ocean model
treats as land at its coarser resolution) with the mean of their already-filled
8 neighbours, sweeping outward up to `passes` cells. Applied to every layer of
3D fields. Dry (land) cells are left as NaN.
"""
function fill_coastal!(A::AbstractArray{Float32}, wet::AbstractMatrix{Bool}; passes::Int=25)
    nx, ny = size(wet)
    for k in 1:(ndims(A) == 3 ? size(A, 3) : 1)
        L = ndims(A) == 3 ? view(A, :, :, k) : A
        any(isfinite, L) || continue
        for _ in 1:passes
            todo = Tuple{Int,Int,Float32}[]
            @inbounds for j in 1:ny, i in 1:nx
                (wet[i, j] && !isfinite(L[i, j])) || continue
                s = 0.0f0; n = 0
                for dj in -1:1, di in -1:1
                    ii = i + di; jj = j + dj
                    if 1 <= ii <= nx && 1 <= jj <= ny && isfinite(L[ii, jj])
                        s += L[ii, jj]; n += 1
                    end
                end
                n > 0 && push!(todo, (i, j, s / n))
            end
            isempty(todo) && break
            for (i, j, v) in todo; L[i, j] = v; end
        end
    end
    return A
end

function _cached_record(f::OceanForcing, name::String, rec::Int)
    key = (name, rec)
    haskey(f.cache, key) && return f.cache[key]
    A = _read_regridded(f, f.vars[name], rec)
    f.bathymetry !== nothing && fill_coastal!(A, f.bathymetry .> 0)
    f.cache[key] = A; push!(f.cache_order, key)
    while length(f.cache_order) > f.cache_max
        old = popfirst!(f.cache_order); delete!(f.cache, old)
    end
    return A
end

"""
    map_forcing_date(times, dt) -> DateTime

Map a model date into the forcing time range: inside the range it is unchanged;
outside, the same calendar day of the nearest available year is used (Feb 29 ->
Feb 28), then clamped to the range. Lets a 1-year file drive multi-year runs.
"""
function map_forcing_date(times::Vector{DateTime}, dt::DateTime)
    isempty(times) && return dt
    t0, t1 = first(times), last(times)
    t0 <= dt <= t1 && return dt
    y = clamp(year(dt), year(t0), year(t1))
    # Dates functions are qualified (CUDA and other packages export clashing names).
    d = Dates.day(dt); m = Dates.month(dt)
    (m == 2 && d == 29 && !isleapyear(y)) && (d = 28)
    mapped = DateTime(y, m, d, Dates.hour(dt), Dates.minute(dt))
    return clamp(mapped, t0, t1)
end

# Bracketing records and blend weight for a date.
function _bracket(times::Vector{DateTime}, dt::DateTime, mode::Symbol)
    n = length(times)
    n <= 1 && return (1, 1, 0.0f0)
    d = map_forcing_date(times, dt)
    i = searchsortedlast(times, d)
    i <= 0 && return (1, 1, 0.0f0)
    i >= n && return (n, n, 0.0f0)
    span = Dates.value(times[i+1] - times[i])
    w = span > 0 ? Float32(Dates.value(d - times[i]) / span) : 0.0f0
    if mode == :nearest
        return w < 0.5f0 ? (i, i, 0.0f0) : (i + 1, i + 1, 0.0f0)
    end
    return (i, i + 1, w)
end

# Fill NaNs (below the sea floor / under land) downward from the last wet layer so
# device kernels never read NaN; also returns the bottom-layer (lon,lat) map.
function _extend_and_bottom!(A::Array{Float32,3}, bathy::Union{Nothing,Matrix{Float32}}, layer_edges)
    nx, ny, nz = size(A)
    bottom = fill(NaN32, nx, ny)
    @inbounds for j in 1:ny, i in 1:nx
        kb = 0
        for k in 1:nz
            isfinite(A[i, j, k]) && (kb = k)
        end
        if bathy !== nothing && bathy[i, j] > 0
            kbath = clamp(searchsortedlast(layer_edges, Float64(bathy[i, j]) - 1e-6), 1, nz)
            kb = kb == 0 ? 0 : min(kb, kbath)
        end
        kb == 0 && continue                      # dry column: left NaN (callers fill)
        bottom[i, j] = A[i, j, kb]
        # first finite value from the top, used to patch any leading gaps
        last = NaN32
        for k in 1:kb
            if isfinite(A[i, j, k]); last = A[i, j, k]; break; end
        end
        for k in 1:nz
            if k <= kb && isfinite(A[i, j, k])
                last = A[i, j, k]
            else
                A[i, j, k] = last                # gaps and everything below the sea floor
            end
        end
    end
    return bottom
end

"""
    ocean_layers_cpu(f, date) -> Dict{String,Matrix{Float32}}, Dict{String,Array{Float32,3}}

Host-side snapshot of every forcing field at `date` (nearest/linear in time):
the 2D habitat layers (explicit 2D, derived surf/bottom, static) and the 3D
fields (NaN-extended below the sea floor).
"""
function ocean_layers_cpu(f::OceanForcing, date::DateTime)
    layers = Dict{String,Matrix{Float32}}()
    fields3 = Dict{String,Array{Float32,3}}()
    for (name, v) in f.vars
        v.kind == :static && continue
        i0, i1, w = _bracket(v.source.times, date, f.time_interp)
        A0 = _cached_record(f, name, i0)
        A = (i1 == i0 || w == 0) ? copy(A0) : (1 - w) .* A0 .+ w .* _cached_record(f, name, i1)
        if v.kind == :d3
            surf = A[:, :, 1]
            bot = _extend_and_bottom!(A, f.bathymetry, f.layer_edges)
            fields3[name] = A
            layers[name * "-surf"] = surf
            haskey(f.vars, name * "-bottom") || (layers[name * "-bottom"] = bot)
        else
            layers[name] = A[:, :, 1]
        end
    end
    for (k, v) in f.static; layers[k] = v; end
    return layers, fields3
end

# -------------------------------------------------------------------
# Habitat suitability from arbitrary 2D layers
# -------------------------------------------------------------------

"""
    suitability_from_layers!(cap, layers, prefs_df, spec_names, month; alias, ocean_mask)

Trapezoidal preference envelope (envi_pref.csv) evaluated on any named 2D layer.
Writes cap[:, :, month, i] for each species/resource name. Pref rows naming a
layer that is not available are ignored (with a one-time warning).
"""
const _WARNED_LAYERS = Set{String}()
function suitability_from_layers!(cap::Array{Float32,4}, layers::Dict{String,Matrix{Float32}},
                                  prefs_df::DataFrame, spec_names::Vector{String}, m::Int;
                                  alias::Dict{String,String}=ocean_var_alias(),
                                  ocean_mask::Union{Nothing,AbstractMatrix{Bool}}=nothing)
    nx, ny = size(cap, 1), size(cap, 2)
    for i in 1:min(length(spec_names), size(cap, 4))
        rows = prefs_df[prefs_df.species .== spec_names[i], :]
        @inbounds for lat in 1:ny, lon in 1:nx
            if ocean_mask !== nothing && !ocean_mask[lon, lat]
                cap[lon, lat, m, i] = 0.0f0; continue
            end
            suit = 1.0f0
            for pr in eachrow(rows)
                vname = lowercase(String(pr.variable))
                vname = get(alias, vname, vname)
                lay = get(layers, vname, nothing)
                if lay === nothing
                    if !(vname in _WARNED_LAYERS)
                        push!(_WARNED_LAYERS, vname)
                        @warn "Habitat preference variable '$(pr.variable)' not available in the ocean forcing; ignored. Available: $(join(sort(collect(keys(layers))), ", "))"
                    end
                    continue
                end
                suit *= _suitability(lay[lon, lat], pr.pref_min, pr.opt_min, pr.opt_max, pr.pref_max)
                suit <= 0.0f0 && break
            end
            cap[lon, lat, m, i] = suit
        end
    end
    return cap
end

_spec_names(files, n_spec, n_res) = begin
    trait = CSV.read(files[files.File .== "focal_trait", :Destination][1], DataFrame)
    resource = CSV.read(files[files.File .== "resource_trait", :Destination][1], DataFrame)
    String.(vcat(trait.SpeciesLong[1:n_spec], resource.SpeciesLong[1:n_res]))
end

_ocean_mask(f::OceanForcing, layers) = begin
    if f.bathymetry !== nothing
        f.bathymetry .> 0
    else
        # wet where the first 3D/2D field is finite
        k = first(sort(collect(keys(layers))))
        isfinite.(layers[k])
    end
end

# -------------------------------------------------------------------
# Bootstrap (initial environment + capacities) and per-step update
# -------------------------------------------------------------------

"""
    bootstrap_environment_from_ocean(f, files, grid, arch, start_date, n_spec, n_res, plt_diags)

Build the initial `MarineEnvironment` and (lon,lat,12,n_spec+n_res) capacity
array from the 3D forcing. The 12 monthly slices are seeded from mid-month dates
of the start year (mapped into the forcing range) so placement/resources have a
valid climatology; thereafter `update_ocean_forcing!` keeps the current month
current.
"""
function bootstrap_environment_from_ocean(f::OceanForcing, files::DataFrame, grid::DataFrame, arch,
                                          start_date::Date, n_spec::Integer, n_res::Integer, plt_diags)
    nx, ny, nz = f.lonres, f.latres, f.depthres
    prefs_df = CSV.read(files[files.File .== "envi_pref", :Destination][1], DataFrame)
    spec_names = _spec_names(files, n_spec, n_res)
    temp_name = haskey(f.vars, "temp") ? "temp" : nothing
    temp_name === nothing && @warn "Ocean forcing has no 'temp' variable; energetics will use a constant 20 C."

    temp4 = fill(20.0f0, nx, ny, nz, 12)
    cap = ones(Float32, nx, ny, 12, n_spec + n_res)
    for m in 1:12
        d = DateTime(year(start_date), m, 15)
        layers, f3 = ocean_layers_cpu(f, d)
        if temp_name !== nothing
            if haskey(f3, temp_name)
                temp4[:, :, :, m] .= _finite_or(f3[temp_name], 20.0f0)
            else                                   # 2D (surface-only) temperature: broadcast over depth
                temp4[:, :, :, m] .= reshape(_finite_or(layers[temp_name], _nanmean_f32(layers[temp_name])), nx, ny, 1)
            end
        end
        suitability_from_layers!(cap, layers, prefs_df, spec_names, m; ocean_mask=_ocean_mask(f, layers))
    end

    data = Dict{String,AbstractArray}("temp" => array_type(arch)(temp4))
    layers, f3 = ocean_layers_cpu(f, DateTime(start_date))
    for (k, A) in f3
        k == "temp" && continue
        data[k] = array_type(arch)(_finite_or(A, 0.0f0))
    end
    for (k, L) in layers
        k == "temp" && continue        # a 2D temperature lives in the 4D "temp" array
        data[k] = array_type(arch)(L)
    end
    if f.bathymetry !== nothing
        data["bathymetry"] = array_type(arch)(f.bathymetry)
    end
    envi = MarineEnvironment(data, month(start_date))

    if plt_diags == 1
        try
            res_dir = files[files.File .== "res_dir", :Destination][1]
            outdir = joinpath(res_dir, "diags", "Environment"); mkpath(outdir)
            for (k, L) in layers
                p = heatmap(L', title="$k ($(start_date))", c=:viridis)
                savefig(p, joinpath(outdir, "$(k)_start.png"))
            end
            capdir = joinpath(res_dir, "diags", "Capacities"); mkpath(capdir)
            for i in 1:length(spec_names), m in 1:12
                p = heatmap(cap[:, :, m, i]', title="$(spec_names[i]) month $m", c=:viridis, clims=(0, 1))
                savefig(p, joinpath(capdir, "$(spec_names[i])_month_$(m)_capacity.png"))
            end
        catch err
            @warn "Could not export ocean-forcing diagnostics: $err"
        end
    end
    @info "Bootstrapped 3D ocean environment: $(nx)x$(ny)x$(nz); 3D fields $(sort(collect(keys(f3)))); 2D layers $(sort(collect(keys(layers))))."
    return envi, cap
end

_finite_or(A::AbstractArray{Float32}, v::Float32) = map(x -> isfinite(x) ? x : v, A)

"""
    update_ocean_forcing!(model, dt::DateTime)

Per-timestep refresh of the 3D forcing on the device. Bracketing records are
uploaded only when they change; with `ocean_time_interp = linear` the blend is a
device-side broadcast each step. Whenever the dominant record changes (or the
calendar month changes) the habitat capacity slice for the current month is
recomputed and recomposed with the benthic structure multiplier.
"""
function update_ocean_forcing!(model, dt::DateTime)
    f = OCEAN_FORCING[]
    f === nothing && return nothing
    arch = model.arch
    envi = model.environment
    m = month(dt)
    dominant = 0
    changed = false

    for (name, v) in f.vars
        v.kind == :static && continue
        i0, i1, w = _bracket(v.source.times, dt, f.time_interp)
        dominant == 0 && (dominant = w < 0.5f0 ? i0 : i1)
        if get(f.loaded_pair, name, (0, 0)) != (i0, i1)
            A0 = copy(_cached_record(f, name, i0)); A1 = i1 == i0 ? A0 : copy(_cached_record(f, name, i1))
            if v.kind == :d3
                _extend_and_bottom!(A0, f.bathymetry, f.layer_edges)
                i1 == i0 || _extend_and_bottom!(A1, f.bathymetry, f.layer_edges)
                fill_v = name == "temp" ? 20.0f0 : 0.0f0
                A0 = _finite_or(A0, fill_v); A1 = i1 == i0 ? A0 : _finite_or(A1, fill_v)
            else
                A0 = A0[:, :, 1]; A1 = i1 == i0 ? A0 : A1[:, :, 1]
                if name == "temp"
                    A0 = _finite_or(A0, _nanmean_f32(A0)); A1 = i1 == i0 ? A0 : _finite_or(A1, _nanmean_f32(A1))
                end
            end
            f.device_r0[name] = array_type(arch)(A0)
            f.device_r1[name] = i1 == i0 ? f.device_r0[name] : array_type(arch)(A1)
            f.loaded_pair[name] = (i0, i1)
            changed = true
        end
        r0 = f.device_r0[name]; r1 = f.device_r1[name]
        if name == "temp"
            dst = view(envi.data["temp"], :, :, :, m)
            if v.kind == :d3
                dst .= (1 - w) .* r0 .+ w .* r1
            else                                   # 2D temperature broadcast over depth
                dst .= reshape((1 - w) .* r0 .+ w .* r1, size(r0, 1), size(r0, 2), 1)
            end
        else
            key = v.kind == :d3 ? name : name
            if !haskey(envi.data, key) || size(envi.data[key]) != size(r0)
                envi.data[key] = similar(r0)
            end
            envi.data[key] .= (1 - w) .* r0 .+ w .* r1
        end
    end

    cap_key = (dominant, m)
    if changed && f.last_capacity_key != cap_key
        f.last_capacity_key = cap_key
        layers, _ = ocean_layers_cpu(f, dt)
        for (k, L) in layers
            if haskey(envi.data, k) && ndims(envi.data[k]) == 2 && size(envi.data[k]) == size(L)
                copyto!(envi.data[k], L)
            elseif !haskey(f.vars, k)
                envi.data[k] = array_type(arch)(L)
            end
        end
        base = capacity_base!(model)
        prefs_df = CSV.read(model.files[model.files.File .== "envi_pref", :Destination][1], DataFrame)
        spec_names = _spec_names(model.files, model.n_species, model.n_resource)
        suitability_from_layers!(base, layers, prefs_df, spec_names, m; ocean_mask=_ocean_mask(f, layers))
        compose_capacities!(model)
    end
    f.dominant_record = dominant
    return nothing
end

# -------------------------------------------------------------------
# Shared helpers used by advection / benthic / behaviour
# -------------------------------------------------------------------

const _BATHY_CACHE = Ref{Any}(nothing)

"""
    bathymetry_depth_cpu(model) -> Union{Nothing, Matrix{Float32}}

Positive sea-floor depth (m) per model cell (0 = land) from whichever
environment path is active (3D ocean forcing, ASC static layer, or legacy
NetCDF), with elevation-polarity auto-detection. Cached per source array.
"""
function bathymetry_depth_cpu(model)
    f = OCEAN_FORCING[]
    f !== nothing && f.bathymetry !== nothing && return f.bathymetry
    haskey(model.environment.data, "bathymetry") || return nothing
    src = model.environment.data["bathymetry"]
    c = _BATHY_CACHE[]
    (c !== nothing && c[1] === src) && return c[2]
    B = Array(src)
    B2 = ndims(B) == 2 ? B : B[:, :, 1]
    out = _normalise_bathymetry(Float32.(coalesce.(B2, NaN32)))
    _BATHY_CACHE[] = (src, out)
    return out
end

const _BATHY_DEVICE = Ref{Any}(nothing)
"Device copy of `bathymetry_depth_cpu` (or a zero-size placeholder when absent)."
function bathymetry_device(model)
    B = bathymetry_depth_cpu(model)
    B === nothing && return (array_type(model.arch)(zeros(Float32, 1, 1)), false)
    c = _BATHY_DEVICE[]
    (c !== nothing && c[1] === B) && return (c[2], true)
    d = array_type(model.arch)(B)
    _BATHY_DEVICE[] = (B, d)
    return (d, true)
end

"""
    ocean_npp_multiplier(date) -> Union{Nothing, Matrix{Float32}}

When the 3D ocean forcing includes an "npp" (or "chl") 2D variable, returns the
relative productivity (value / domain-mean over the whole record), clamped to
[0.2, 5], used by resource_growth! to scale resource carrying capacity, matching
the ASC "relpp" behaviour.
"""
const _OCEAN_NPP_REF = Ref{Any}(nothing)
function ocean_npp_multiplier(date::Date)
    f = OCEAN_FORCING[]
    f === nothing && return nothing
    name = haskey(f.vars, "npp") ? "npp" : haskey(f.vars, "chl") ? "chl" : nothing
    name === nothing && return nothing
    v = f.vars[name]
    if _OCEAN_NPP_REF[] === nothing
        s = 0.0; n = 0
        for k in 1:max(1, length(v.source.times))
            for x in _cached_record(f, name, k)
                isfinite(x) && (s += x; n += 1)
            end
        end
        _OCEAN_NPP_REF[] = n > 0 && s > 0 ? s / n : 1.0
    end
    i0, i1, w = _bracket(v.source.times, DateTime(date), f.time_interp)
    A = _cached_record(f, name, i0)[:, :, 1]
    i1 != i0 && (A = (1 - w) .* A .+ w .* _cached_record(f, name, i1)[:, :, 1])
    return map(x -> isfinite(x) ? clamp(Float32(x / _OCEAN_NPP_REF[]), 0.2f0, 5.0f0) : 1.0f0, A)
end

_nanmean_f32(A) = (v = filter(isfinite, vec(A)); isempty(v) ? 20.0f0 : Float32(sum(v) / length(v)))
