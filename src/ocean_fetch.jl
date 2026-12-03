# ===================================================================
# Automated Ocean-Model Data Retrieval (subset + local cache)
# ===================================================================
#
#   fetch_ocean_data("examples/SEDAR/GulfOfMexico/data_prep/ocean_fetch.csv")
#
# reads a key,value configuration, downloads ONLY the requested
# region / depths / dates / variables from the chosen ocean model, writes one
# CF NetCDF cache file plus a matching `ocean_forcing.csv` mapping that the
# model loads directly (files.csv row `ocean_forcing`). Re-running with the same
# settings re-uses the cache (`overwrite = 0`).
#
# Sources (`source` key):
#   cefi     NOAA CEFI regional MOM6-COBALT (NWA12 covers the Gulf of America /
#            Mexico, U.S. East Coast and Caribbean; NEP and Pacific Islands too).
#            Public AWS Open Data; Julia-native byte-range reads through CEFI's
#            kerchunk references -- no credentials, no Python. Monthly 3D T, S,
#            u, v, O2 (+ bottom fields, NPP), or daily surface/bottom fields.
#   hycom    HYCOM GOFS 3.1 / ESPC via THREDDS NetCDF Subset Service (NCSS) at
#            ncss.hycom.org (falls back to OPeNDAP). No credentials.
#   glorys   Copernicus Marine GLORYS12 reanalysis via the official
#            `copernicusmarine` command-line toolbox (free account required:
#            run `copernicusmarine login` once). Copernicus retired its
#            OPeNDAP endpoints and serves Blosc-compressed ARCO Zarr behind a
#            catalogue, so the official client is the robust route.
#   opendap  Any OPeNDAP/THREDDS dataset (e.g. ROMS, NEMO, a local THREDDS):
#            set `url` and per-variable names (`var_temp = thetao`, ...).
#
# Common keys: lon_min, lon_max, lat_min, lat_max, depth_max, start_date,
# end_date (yyyy-mm-dd), variables (comma list of canonical names:
# temp, salt, u, v, w, o2, temp-bottom, salt-bottom, o2-bottom, temp-surf,
# ssh, npp, chl, bathymetry), output (NetCDF path), forcing_csv (mapping path).
# Source-specific keys are documented with each fetcher below.
# ===================================================================

const _CEFI_BUCKET = "https://noaa-oar-cefi-regional-mom6-pds.s3.amazonaws.com"

# canonical name => (CEFI variable, kind, unit scale to model units)
const _CEFI_VARS_MONTHLY = Dict(
    "temp" => ("thetao", :d3, 1.0), "salt" => ("so", :d3, 1.0),
    "u" => ("uo_rotate", :d3, 1.0), "v" => ("vo_rotate", :d3, 1.0),
    "o2" => ("o2", :d3, 1.025 * 32000.0),               # mol kg-1 -> mg L-1
    "temp-bottom" => ("tob", :d2, 1.0), "salt-bottom" => ("sob", :d2, 1.0),
    "temp-surf" => ("tos", :d2, 1.0), "salt-surf" => ("sos", :d2, 1.0),
    "o2-bottom" => ("btm_o2", :d2, 1.025 * 32000.0),
    "ssh" => ("zos", :d2, 1.0), "npp" => ("wc_vert_int_npp", :d2, 1.0), "chl" => ("chlos", :d2, 1.0),
    "mld" => ("MLD_003", :d2, 1.0),
)
const _CEFI_VARS_DAILY = Dict(
    "temp-surf" => ("tos", :d2, 1.0), "salt-surf" => ("sos", :d2, 1.0),
    "temp-bottom" => ("tob", :d2, 1.0), "salt-bottom" => ("sob", :d2, 1.0),
    "o2-bottom" => ("btm_o2", :d2, 1.025 * 32000.0), "chl" => ("chlos", :d2, 1.0),
    "u-surf" => ("ssu_rotate", :d2, 1.0), "v-surf" => ("ssv_rotate", :d2, 1.0),
)

function _read_kv_config(path::AbstractString)
    df = CSV.read(path, DataFrame; stringtype=String, header=true)
    cfg = Dict{String,String}()
    for r in eachrow(df)
        k = lowercase(strip(string(r[1]))); v = ismissing(r[2]) ? "" : strip(string(r[2]))
        cfg[k] = v
    end
    return cfg
end

_cfg(cfg, k, default) = (v = get(cfg, k, ""); isempty(v) ? default : v)
_cfgf(cfg, k, default) = parse(Float64, _cfg(cfg, k, string(default)))

"""
    fetch_ocean_data(config_csv; base_dir=dirname(config_csv)) -> (nc_path, forcing_csv)

Download/subset ocean-model output as configured and write the cache NetCDF and
the `ocean_forcing.csv` mapping (paths relative to `base_dir` unless absolute).
"""
function fetch_ocean_data(config_csv::AbstractString; base_dir::AbstractString=dirname(abspath(config_csv)))
    cfg = _read_kv_config(config_csv)
    rel(p) = isabspath(p) ? p : joinpath(base_dir, p)
    out = rel(_cfg(cfg, "output", "ocean_forcing_cache.nc"))
    mapping = rel(_cfg(cfg, "forcing_csv", "ocean_forcing.csv"))
    if isfile(out) && _cfg(cfg, "overwrite", "0") in ("0", "false")
        @info "Ocean data cache already exists, skipping download: $out (set overwrite = 1 to refresh)"
        isfile(mapping) || _write_forcing_csv(mapping, out, cfg, base_dir)
        return out, mapping
    end
    mkpath(dirname(out))
    src = lowercase(_cfg(cfg, "source", "cefi"))
    if src == "cefi"
        fetch_cefi(cfg, out)
    elseif src == "hycom"
        fetch_hycom(cfg, out)
    elseif src == "glorys"
        fetch_glorys(cfg, out)
    elseif src == "opendap"
        fetch_opendap(cfg, out)
    else
        error("Unknown ocean data source '$src' (use cefi, hycom, glorys or opendap)")
    end
    _write_forcing_csv(mapping, out, cfg, base_dir)
    @info "Ocean forcing written: $out  (mapping: $mapping)"
    return out, mapping
end

# Mapping CSV: every non-coordinate variable in the cache, canonical names = the
# cache variable names (fetchers always write canonical names).
function _write_forcing_csv(mapping::AbstractString, nc::AbstractString, cfg, base_dir)
    relnc = relpath(nc, dirname(abspath(mapping)))
    rows = String[]
    NCDataset(nc) do ds
        for k in keys(ds)
            k in ("lon", "lat", "depth", "time") && continue
            dk = [_classify_dim(ds, d) for d in dimnames(ds[k])]
            (:lon in dk && :lat in dk) || continue
            kind = :depth in dk ? "3d" : (:time in dk ? "2d" : "static")
            push!(rows, "$k,$relnc,$k,$kind,1,0")
        end
    end
    open(mapping, "w") do io
        println(io, "variable,file,nc_var,type,scale,offset")
        foreach(r -> println(io, r), rows)
    end
    return mapping
end

# Write the common cache layout. `fields` : name => (array, kind) with arrays in
# Julia order (lon, lat[, depth], time) for :d3/:d2 or (lon, lat) for :static.
function _write_cache_nc(path, lon, lat, depth, times::Vector{DateTime}, fields::Dict; attrs=Dict{String,String}())
    isfile(path) && rm(path)
    NCDataset(path, "c") do ds
        for (k, v) in attrs; ds.attrib[k] = v; end
        ds.attrib["Conventions"] = "CF-1.8"
        ds.attrib["history"] = "Created by SwimmingIndividuals fetch_ocean_data on $(now())"
        defDim(ds, "lon", length(lon)); defDim(ds, "lat", length(lat))
        defDim(ds, "depth", length(depth)); defDim(ds, "time", length(times))
        defVar(ds, "lon", Float64.(lon), ("lon",); attrib=["units" => "degrees_east", "axis" => "X"])
        defVar(ds, "lat", Float64.(lat), ("lat",); attrib=["units" => "degrees_north", "axis" => "Y"])
        defVar(ds, "depth", Float64.(depth), ("depth",); attrib=["units" => "m", "positive" => "down", "axis" => "Z"])
        defVar(ds, "time", times, ("time",); attrib=["units" => "days since 1950-01-01", "calendar" => "standard", "axis" => "T"])
        for (name, (A, kind)) in fields
            dims = kind == :d3 ? ("lon", "lat", "depth", "time") : kind == :d2 ? ("lon", "lat", "time") : ("lon", "lat")
            v = defVar(ds, name, Float32, dims; deflatelevel=4, fillvalue=NaN32)
            v[ntuple(_ -> Colon(), ndims(A))...] = Float32.(A)
        end
    end
    return path
end

# -------------------------------------------------------------------
# CEFI (MOM6) via kerchunk references + HTTP byte ranges
# -------------------------------------------------------------------

function _http_get(url::AbstractString; range::Union{Nothing,Tuple{Int,Int}}=nothing, retries::Int=5)
    hdrs = range === nothing ? Pair{String,String}[] : ["Range" => "bytes=$(range[1])-$(range[2])"]
    for attempt in 1:retries
        try
            io = IOBuffer()
            resp = Downloads.request(url; output=io, headers=hdrs, timeout=600)
            (resp.status in (200, 206)) || error("HTTP $(resp.status) for $url")
            return take!(io)
        catch err
            attempt == retries && rethrow(err)
            sleep(2.0^attempt)
        end
    end
end

_s3_to_https(u::AbstractString) = startswith(u, "s3://") ?
    (parts = split(u[6:end], "/"; limit=2); "https://$(parts[1]).s3.amazonaws.com/$(parts[2])") : u

const _ZDTYPES = Dict("<f4" => Float32, "<f8" => Float64, "<i2" => Int16, "<i4" => Int32, "<i8" => Int64,
                      "|u1" => UInt8, "<u2" => UInt16)

function _zarr_decode(meta, raw::Vector{UInt8})
    filters = get(meta, "filters", nothing)
    if filters !== nothing
        for f in reverse(collect(filters))
            id = string(f["id"])
            if id == "zlib"
                raw = transcode(ZlibDecompressor, raw)
            elseif id == "shuffle"
                es = Int(f["elementsize"]); n = length(raw) ÷ es
                out = similar(raw)
                @inbounds for i in 0:(n - 1), b in 0:(es - 1)
                    out[i * es + b + 1] = raw[b * n + i + 1]
                end
                raw = out
            else
                error("Unsupported zarr filter '$id'")
            end
        end
    end
    comp = get(meta, "compressor", nothing)
    if comp !== nothing
        string(comp["id"]) == "zlib" || error("Unsupported zarr compressor $(comp["id"])")
        raw = transcode(ZlibDecompressor, raw)
    end
    T = _ZDTYPES[string(meta["dtype"])]
    return reinterpret(T, raw)
end

struct KerchunkVar
    refs::Any
    name::String
    meta::Any
    shape::Vector{Int}      # C order
    chunks::Vector{Int}
end

const _KC_JSON_CACHE = Dict{String,Any}()
function _kerchunk_open(json_url::AbstractString, name::AbstractString)
    refs = get!(_KC_JSON_CACHE, json_url) do
        JSON.parse(String(_http_get(json_url)))["refs"]
    end
    meta = JSON.parse(string(refs["$name/.zarray"]))
    KerchunkVar(refs, name, meta, Int.(collect(meta["shape"])), Int.(collect(meta["chunks"])))
end

function _kerchunk_chunk(kv::KerchunkVar, key::String)
    T = _ZDTYPES[string(kv.meta["dtype"])]
    k = "$(kv.name)/$key"
    if !haskey(kv.refs, k)
        return fill(T <: AbstractFloat ? T(NaN) : zero(T), reverse(kv.chunks)...)
    end
    ref = kv.refs[k]
    raw = if ref isa AbstractString
        startswith(ref, "base64:") ? base64decode(ref[8:end]) : Vector{UInt8}(codeunits(ref))
    else
        url, off, len = string(ref[1]), Int(ref[2]), Int(ref[3])
        _http_get(_s3_to_https(url); range=(off, off + len - 1))
    end
    return reshape(collect(_zarr_decode(kv.meta, raw)), reverse(kv.chunks)...)   # Julia (fastest-first) order
end

"""
    _kerchunk_read(kv, ranges) -> Array (Julia order = reversed C order)

`ranges` are 1-based UnitRanges in C (zarr) dimension order.
"""
function _kerchunk_read(kv::KerchunkVar, ranges::Vector{UnitRange{Int}})
    T = _ZDTYPES[string(kv.meta["dtype"])]
    nd = length(kv.shape)
    out = Array{T}(undef, reverse(length.(ranges))...)
    cidx = [((first(r) - 1) ÷ c):((last(r) - 1) ÷ c) for (r, c) in zip(ranges, kv.chunks)]
    for ci in Iterators.product(cidx...)
        key = join(string.(ci), ".")
        chunk = _kerchunk_chunk(kv, key)
        src = Vector{UnitRange{Int}}(undef, nd); dst = Vector{UnitRange{Int}}(undef, nd)
        for d in 1:nd
            c0 = ci[d] * kv.chunks[d]                       # 0-based chunk origin
            a = max(first(ranges[d]) - 1, c0); b = min(last(ranges[d]) - 1, c0 + kv.chunks[d] - 1)
            src[d] = (a - c0 + 1):(b - c0 + 1); dst[d] = (a - first(ranges[d]) + 2):(b - first(ranges[d]) + 2)
        end
        out[reverse(dst)...] = chunk[reverse(src)...]
    end
    return out
end

function _cefi_list(prefix::AbstractString)
    keys_ = String[]; token = ""
    while true
        url = "$(_CEFI_BUCKET)/?list-type=2&prefix=$(prefix)" * (isempty(token) ? "" : "&continuation-token=$(HTTP_escape(token))")
        xml = String(_http_get(url))
        append!(keys_, [m.captures[1] for m in eachmatch(r"<Key>([^<]+)</Key>", xml)])
        m = match(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
        m === nothing && break
        token = m.captures[1]
    end
    return keys_
end
HTTP_escape(s) = join([isletter(c) || isdigit(c) || c in "-_.~" ? string(c) : join(["%" * uppercase(string(b, base=16, pad=2)) for b in codeunits(string(c))]) for c in s])

"""
CEFI keys:
  region       northwest_atlantic (default) | northeast_pacific | pacific_islands
  experiment   hindcast (default) | seasonal_reforecast | decadal_forecast | ...
  frequency    monthly (default; 3D available) | daily (surface/bottom 2D only)
  release      e.g. r20250715 (default: newest available)
  depth_max    deepest native level to keep (m, default 250)
"""
function fetch_cefi(cfg::Dict, out::AbstractString)
    region = _cfg(cfg, "region", "northwest_atlantic"); exper = _cfg(cfg, "experiment", "hindcast")
    freq = _cfg(cfg, "frequency", "monthly")
    prefix = "$region/full_domain/$exper/$freq/regrid/"
    allkeys = _cefi_list(prefix)
    releases = sort(unique([m.captures[1] for k in allkeys for m in (match(r"/regrid/(r\d+)/", k),) if m !== nothing]))
    isempty(releases) && error("No CEFI regridded data under $prefix")
    release = _cfg(cfg, "release", last(releases))
    table = freq == "daily" ? _CEFI_VARS_DAILY : _CEFI_VARS_MONTHLY
    wanted = lowercase.(strip.(split(_cfg(cfg, "variables", "temp,salt,u,v,o2,temp-bottom,o2-bottom"), ",")))

    lon0, lon1 = _cfgf(cfg, "lon_min", -98.0), _cfgf(cfg, "lon_max", -81.0)
    lat0, lat1 = _cfgf(cfg, "lat_min", 24.0), _cfgf(cfg, "lat_max", 31.0)
    zmax = _cfgf(cfg, "depth_max", 250.0)
    d0 = DateTime(Date(_cfg(cfg, "start_date", "2019-01-01"))); d1 = DateTime(Date(_cfg(cfg, "end_date", "2019-12-31")))

    jsonkey(var) = begin
        ks = filter(k -> occursin("/$release/$var.", k) && endswith(k, ".json"), allkeys)
        isempty(ks) && error("CEFI variable '$var' not found for $region/$exper/$freq/$release")
        "$(_CEFI_BUCKET)/$(first(ks))"
    end

    # coordinates & subset indices from the first requested variable
    fields = Dict{String,Any}()
    lon = lat = depth = nothing; times = DateTime[]
    tr = yr = xr = zr = nothing
    for canon in wanted
        canon == "bathymetry" && continue
        haskey(table, canon) || (@warn "CEFI $freq has no mapping for '$canon'; skipped"; continue)
        var, kind, scale = table[canon]
        url = jsonkey(var)
        if lon === nothing
            lonk = _kerchunk_open(url, "lon"); lonv = _kerchunk_read(lonk, [1:lonk.shape[1]])
            latk = _kerchunk_open(url, "lat"); latv = _kerchunk_read(latk, [1:latk.shape[1]])
            tk = _kerchunk_open(url, "time"); tv = _kerchunk_read(tk, [1:tk.shape[1]])
            tunits = string(JSON.parse(string(tk.refs["time/.zattrs"]))["units"])
            mt = match(r"(\w+) since (\d{4}-\d{2}-\d{2})", tunits)
            t0 = DateTime(Date(mt.captures[2])); unit = mt.captures[1]
            alltimes = [t0 + (unit == "days" ? Millisecond(round(Int, x * 86400000)) : Millisecond(round(Int, x * 3600000))) for x in tv]
            xr = findfirst(>=(lon0), lonv) - 1 |> x -> max(1, x):min(length(lonv), findlast(<=(lon1), lonv) + 1)
            yr = findfirst(>=(lat0), latv) - 1 |> y -> max(1, y):min(length(latv), findlast(<=(lat1), latv) + 1)
            it = findall(t -> d0 - Day(16) <= t <= d1 + Day(16), alltimes)
            isempty(it) && error("No CEFI records between $d0 and $d1")
            tr = first(it):last(it)
            lon = lonv[xr]; lat = latv[yr]; times = alltimes[tr]
        end
        @info "CEFI: reading $var for $(length(tr)) record(s)..."
        kv = _kerchunk_open(url, var)
        if kind == :d3
            if depth === nothing
                zk = _kerchunk_open(url, "z_l"); zv = _kerchunk_read(zk, [1:zk.shape[1]])
                zr = 1:max(1, searchsortedlast(zv, zmax)); depth = zv[zr]
            end
            A = _kerchunk_read(kv, [tr, zr, yr, xr])               # Julia order (x, y, z, t)
        else
            A = _kerchunk_read(kv, [tr, yr, xr])                   # (x, y, t)
        end
        fields[canon] = (Float32.(A) .* Float32(scale), kind)
    end
    depth === nothing && (depth = [0.0])

    if "bathymetry" in wanted
        fields["bathymetry"] = (_cefi_bathymetry(region, lon, lat), :static)
    end
    _write_cache_nc(out, lon, lat, depth, times, fields;
                    attrs=Dict("source" => "NOAA CEFI regional MOM6 $region $exper $freq $release",
                               "references" => "Ross et al. (2023) GMD 16:6943, doi:10.5194/gmd-16-6943-2023"))
end

# Sea-floor depth from the native-grid ocean_static file, nearest-neighbour onto
# the regridded lon/lat (positive down; NaN on land).
function _cefi_bathymetry(region, lon, lat)
    keys_ = _cefi_list("$region/full_domain/hindcast/daily/raw/")
    st = filter(k -> endswith(k, "ocean_static.nc"), keys_)
    isempty(st) && (@warn "CEFI ocean_static.nc not found; bathymetry skipped"; return fill(NaN32, length(lon), length(lat)))
    tmp = tempname() * ".nc"
    write(tmp, _http_get("$(_CEFI_BUCKET)/$(last(st))"))
    B = fill(NaN32, length(lon), length(lat))
    NCDataset(tmp) do ds
        glon = Float64.(Array(ds["geolon"])); glat = Float64.(Array(ds["geolat"]))
        dep = Float32.(coalesce.(Array(ds["deptho"]), NaN32))
        wet = haskey(ds, "wet") ? Array(ds["wet"]) : ones(size(dep))
        tree = KDTree(permutedims(hcat(vec(glon), vec(glat))))
        for j in eachindex(lat), i in eachindex(lon)
            k, _ = nn(tree, [Float64(lon[i]), Float64(lat[j])])
            B[i, j] = wet[k] > 0 ? dep[k] : NaN32
        end
    end
    rm(tmp; force=true)
    return B
end

# -------------------------------------------------------------------
# HYCOM via NCSS (THREDDS NetCDF Subset Service)
# -------------------------------------------------------------------
"""
HYCOM keys:
  dataset    THREDDS path (default GLBy0.08/expt_93.0: GOFS 3.1, Dec 2018 - Sep 2024;
             use e.g. GLBv0.08/expt_53.X for 1994-2015 reanalysis, or an ESPC-D path)
  server     default https://ncss.hycom.org/thredds/ncss/grid
  chunk_days days per request (default 31; NCSS limits request size)
  time_stride  keep every n-th record (default 1; HYCOM is 3-hourly)
"""
function fetch_hycom(cfg::Dict, out::AbstractString)
    names = Dict("temp" => "water_temp", "salt" => "salinity", "u" => "water_u", "v" => "water_v", "ssh" => "surf_el")
    wanted = filter(w -> haskey(names, w), lowercase.(strip.(split(_cfg(cfg, "variables", "temp,salt,u,v"), ","))))
    server = _cfg(cfg, "server", "https://ncss.hycom.org/thredds/ncss/grid")
    dataset = _cfg(cfg, "dataset", "GLBy0.08/expt_93.0")
    d0 = Date(_cfg(cfg, "start_date", "2019-01-01")); d1 = Date(_cfg(cfg, "end_date", "2019-01-31"))
    step = Day(parse(Int, _cfg(cfg, "chunk_days", "31")))
    stride = _cfg(cfg, "time_stride", "8")
    tmpdir = mktempdir()
    parts = String[]
    t = d0
    while t <= d1
        te = min(t + step - Day(1), d1)
        q = join(["var=$(names[w])" for w in wanted], "&") *
            "&north=$(_cfg(cfg, "lat_max", "31"))&south=$(_cfg(cfg, "lat_min", "24"))" *
            "&east=$(_cfg(cfg, "lon_max", "-81"))&west=$(_cfg(cfg, "lon_min", "-98"))" *
            "&disableProjSubset=on&horizStride=1&timeStride=$stride&addLatLon=true&accept=netcdf4" *
            "&time_start=$(t)T00:00:00Z&time_end=$(te)T23:59:59Z"
        url = "$server/$dataset?$q"
        f = joinpath(tmpdir, "hycom_$(t).nc")
        @info "HYCOM: requesting $t .. $te"
        write(f, _http_get(url))
        push!(parts, f)
        t = te + Day(1)
    end
    _merge_parts(parts, out, Dict(names[w] => w for w in wanted), _cfgf(cfg, "depth_max", 250.0);
                 attrs=Dict("source" => "HYCOM $dataset via NCSS ($server)"))
    rm(tmpdir; recursive=true, force=true)
end

# Concatenate downloaded part files along time, renaming variables to canonical
# names and trimming depth, into the common cache layout.
function _merge_parts(parts::Vector{String}, out::AbstractString, rename::Dict{String,String}, zmax::Float64;
                      attrs=Dict{String,String}())
    lon = lat = depth = nothing; zr = nothing
    times = DateTime[]; acc = Dict{String,Vector{Array{Float32}}}(); kinds = Dict{String,Symbol}()
    for p in parts
        NCDataset(p) do ds
            for (src, canon) in rename
                haskey(ds, src) || continue
                var = ds[src]; kinds_d = [_classify_dim(ds, d) for d in dimnames(var)]
                if lon === nothing
                    lon = _wrap180.(Array(_coord_var(ds, :lon, var))); lat = Array(_coord_var(ds, :lat, var))
                end
                A = Float32.(coalesce.(Array(var), NaN32))
                order = [findfirst(==(k), kinds_d) for k in (:lon, :lat, :depth, :time) if k in kinds_d]
                A = permutedims(A, order)
                if :depth in kinds_d
                    if depth === nothing
                        zv = abs.(Array(_coord_var(ds, :depth, var))); zr = 1:max(1, searchsortedlast(zv, zmax)); depth = zv[zr]
                    end
                    A = A[:, :, zr, :]; kinds[canon] = :d3
                else
                    kinds[canon] = :d2
                end
                push!(get!(acc, canon, Array{Float32}[]), A)
            end
            tv = _source_times(ds, first(k for k in keys(rename) if haskey(ds, k)))
            append!(times, tv)
        end
    end
    fields = Dict{String,Any}(k => (cat(v...; dims=ndims(v[1])), kinds[k]) for (k, v) in acc)
    p = sortperm(lon)
    for (k, (A, kd)) in fields
        fields[k] = (selectdim(A, 1, p) |> collect, kd)
    end
    _write_cache_nc(out, lon[p], lat, depth === nothing ? [0.0] : depth, times, fields; attrs=attrs)
end

# -------------------------------------------------------------------
# GLORYS via the official copernicusmarine toolbox
# -------------------------------------------------------------------
"""
GLORYS keys:
  dataset_id   default cmems_mod_glo_phy_my_0.083deg_P1D-m (daily; use ..._P1M-m for monthly)
  executable   default `copernicusmarine` (pip install copernicusmarine; `copernicusmarine login`)
Variables: temp (thetao), salt (so), u (uo), v (vo), ssh (zos), temp-bottom (bottomT).
"""
function fetch_glorys(cfg::Dict, out::AbstractString)
    names = Dict("temp" => "thetao", "salt" => "so", "u" => "uo", "v" => "vo", "ssh" => "zos", "temp-bottom" => "bottomT")
    wanted = filter(w -> haskey(names, w), lowercase.(strip.(split(_cfg(cfg, "variables", "temp,salt,u,v"), ","))))
    exe = _cfg(cfg, "executable", "copernicusmarine")
    Sys.which(exe) === nothing && error("""
        GLORYS download needs the Copernicus Marine toolbox on PATH:
            pip install copernicusmarine
            copernicusmarine login
        (or set `executable` in the fetch config). Alternatively download a subset
        from https://data.marine.copernicus.eu and list it in ocean_forcing.csv.""")
    tmp = tempname() * ".nc"
    cmd = `$exe subset --dataset-id $(_cfg(cfg, "dataset_id", "cmems_mod_glo_phy_my_0.083deg_P1D-m"))
           $(vcat([["--variable", names[w]] for w in wanted]...))
           --minimum-longitude $(_cfg(cfg, "lon_min", "-98")) --maximum-longitude $(_cfg(cfg, "lon_max", "-81"))
           --minimum-latitude $(_cfg(cfg, "lat_min", "24")) --maximum-latitude $(_cfg(cfg, "lat_max", "31"))
           --minimum-depth 0 --maximum-depth $(_cfg(cfg, "depth_max", "250"))
           --start-datetime $(_cfg(cfg, "start_date", "2019-01-01"))T00:00:00
           --end-datetime $(_cfg(cfg, "end_date", "2019-12-31"))T23:59:59
           --output-directory $(dirname(tmp)) --output-filename $(basename(tmp))`
    @info "GLORYS: running $(cmd)"
    run(cmd)
    _merge_parts([tmp], out, Dict(names[w] => w for w in wanted), _cfgf(cfg, "depth_max", 250.0);
                 attrs=Dict("source" => "Copernicus Marine GLORYS12 $(_cfg(cfg, "dataset_id", ""))"))
    rm(tmp; force=true)
end

# -------------------------------------------------------------------
# Generic OPeNDAP / THREDDS
# -------------------------------------------------------------------
"""
OPeNDAP keys:
  url          dataset URL (e.g. https://tds.hycom.org/thredds/dodsC/GLBy0.08/expt_93.0)
  var_<name>   source variable name for each canonical name, e.g. var_temp = water_temp
"""
function fetch_opendap(cfg::Dict, out::AbstractString)
    url = _cfg(cfg, "url", "")
    isempty(url) && error("opendap source needs a `url`")
    wanted = lowercase.(strip.(split(_cfg(cfg, "variables", "temp,salt,u,v"), ",")))
    rename = Dict(_cfg(cfg, "var_$w", w) => w for w in wanted)
    lon0, lon1 = _cfgf(cfg, "lon_min", -98.0), _cfgf(cfg, "lon_max", -81.0)
    lat0, lat1 = _cfgf(cfg, "lat_min", 24.0), _cfgf(cfg, "lat_max", 31.0)
    d0 = DateTime(Date(_cfg(cfg, "start_date", "2019-01-01"))); d1 = DateTime(Date(_cfg(cfg, "end_date", "2019-01-31")))
    zmax = _cfgf(cfg, "depth_max", 250.0)
    tmp = tempname() * ".nc"
    NCDataset(url) do ds
        first_var = ds[first(keys(rename))]
        lonv = _wrap180.(Array(_coord_var(ds, :lon, first_var))); latv = Array(_coord_var(ds, :lat, first_var))
        xi = findall(l -> lon0 <= l <= lon1, lonv); yi = findall(l -> lat0 <= l <= lat1, latv)
        tv = _source_times(ds, first(keys(rename)))
        ti = findall(t -> d0 <= t <= d1, tv)
        (isempty(xi) || isempty(yi) || isempty(ti)) && error("OPeNDAP subset is empty; check bbox/dates")
        fields = Dict{String,Any}(); depth = [0.0]
        for (src, canon) in rename
            var = ds[src]; kinds = [_classify_dim(ds, d) for d in dimnames(var)]
            ix = Any[]
            for k in kinds
                push!(ix, k == :lon ? (minimum(xi):maximum(xi)) : k == :lat ? (minimum(yi):maximum(yi)) :
                          k == :time ? (minimum(ti):maximum(ti)) : Colon())
            end
            if :depth in kinds
                zv = abs.(Array(_coord_var(ds, :depth, var))); zr = 1:max(1, searchsortedlast(zv, zmax))
                ix[findfirst(==(:depth), kinds)] = zr; depth = zv[zr]
            end
            @info "OPeNDAP: reading $src"
            A = Float32.(coalesce.(var[ix...], NaN32))
            order = [findfirst(==(k), kinds) for k in (:lon, :lat, :depth, :time) if k in kinds]
            fields[canon] = (permutedims(A, order), :depth in kinds ? :d3 : :d2)
        end
        lon = lonv[minimum(xi):maximum(xi)]; p = sortperm(lon)
        for (k, (A, kd)) in fields; fields[k] = (collect(selectdim(A, 1, p)), kd); end
        _write_cache_nc(out, lon[p], latv[minimum(yi):maximum(yi)], depth, tv[minimum(ti):maximum(ti)], fields;
                        attrs=Dict("source" => "OPeNDAP $url"))
    end
end

# -------------------------------------------------------------------
# BOEM platform import -> structures.csv
# -------------------------------------------------------------------
"""
    import_boem_platforms(boem_csv, out_csv; lon_range, lat_range, fate="removed",
                          default_height_m=nothing)

Convert a BOEM Gulf of America OCS platform/structure export (Data Center ->
Platform/Rig -> "Platform Structures" / "PlatStruc" delimited download) into the
SwimmingIndividuals `structures.csv` format. Column names are matched loosely
(e.g. "Latitude"/"LAT", "Install Date", "Removal Date", "Water Depth"), so
minor changes in BOEM headers are tolerated. Structure height defaults to the
water depth (a jacket spans the water column) unless `default_height_m` is given.
Removed platforms keep `fate` (use "reefed" for Rigs-to-Reefs scenarios).
"""
function import_boem_platforms(boem_csv::AbstractString, out_csv::AbstractString;
                               lon_range=(-98.0, -81.0), lat_range=(24.0, 31.0),
                               fate::AbstractString="removed", default_height_m=nothing)
    df = CSV.read(boem_csv, DataFrame; stringtype=String)
    norm(s) = replace(lowercase(string(s)), r"[^a-z]" => "")
    find(cands...) = begin
        for c in cands, n in names(df)
            occursin(c, norm(n)) && return n
        end
        nothing
    end
    clat = find("latitude", "lat"); clon = find("longitude", "lon")
    (clat === nothing || clon === nothing) && error("Could not find latitude/longitude columns in $boem_csv")
    cid = find("complexidnumber", "complexid", "structurenumber", "structureid")
    cinst = find("installdate", "install"); crem = find("removaldate", "removal", "remove")
    cdep = find("waterdepth", "depth")
    pdate(x) = begin
        (ismissing(x) || isempty(strip(string(x)))) && return ""
        s = strip(string(x))
        for fmt in (dateformat"yyyy-mm-dd", dateformat"mm/dd/yyyy", dateformat"dd-u-yy", dateformat"yyyymmdd")
            d = tryparse(Date, s, fmt); d === nothing || return string(d.year < 100 ? d + Year(1900) : d)
        end
        ""
    end
    n = 0
    open(out_csv, "w") do io
        println(io, "id,type,lon,lat,height_m,influence_radius_m,complexity,install_date,removal_date,fate,reef_type,reef_height_m")
        for (k, r) in enumerate(eachrow(df))
            lat = tryparse(Float64, string(r[clat])); lon = tryparse(Float64, string(r[clon]))
            (lat === nothing || lon === nothing) && continue
            lon > 0 && (lon = -lon)                                  # BOEM exports sometimes omit the sign
            (lon_range[1] <= lon <= lon_range[2] && lat_range[1] <= lat <= lat_range[2]) || continue
            wd = cdep === nothing ? nothing : tryparse(Float64, string(r[cdep]))
            wd !== nothing && wd > 3000 && (wd *= 0.3048)            # feet -> m when obviously in feet
            h = default_height_m !== nothing ? default_height_m : (wd === nothing ? 30.0 : wd)
            id = cid === nothing ? "boem_$k" : "boem_" * string(r[cid])
            println(io, "$id,platform,$lon,$lat,$(round(h, digits=1)),300,1,$(cinst === nothing ? "" : pdate(r[cinst])),$(crem === nothing ? "" : pdate(r[crem])),$fate,artificial_reef,")
            n += 1
        end
    end
    @info "Wrote $n platform(s) to $out_csv"
    return out_csv
end
