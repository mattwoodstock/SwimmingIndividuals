# ===================================================================
# Seabed Sediment Habitats from dbSEABED (gravel, sand, mud, rock)
# ===================================================================
#
#   fetch_dbseabed("examples/SEDAR/GulfOfMexico/data_prep/seabed_fetch.csv")
#
# Downloads the dbSEABED gridded surficial-sediment products (Jenkins; INSTAAR,
# University of Colorado; distributed by CSDMS) and turns them into rastered
# benthic habitat layers on the MODEL grid, written to the NetCDF that the
# benthic module reads (files.csv row `benthic_raster`):
#
#   gravel, sand, mud   fraction of the cell's sea floor that is unconsolidated
#                       sediment of that class: (1 - rock) * class share, where
#                       the gravel/sand/mud shares are re-closed to sum to 1
#   hard_bottom         exposed-rock fraction (dbSEABED "rck")
#   <type>_uncertainty  dbSEABED total uncertainty (fraction); informational,
#                       ignored as a habitat layer by the loader
#
# Together the four classes partition the sea floor (they sum to 1 where data
# exist), so species-specific `attraction` values in benthic_pref.csv act as
# relative densities across bottom types; a negative attraction expresses
# avoidance (the capacity multiplier is floored at 0). Other layers already in
# an existing benthic raster (e.g. coral_reef) can be carried over unchanged.
#
# Config keys (key,value CSV):
#   region        dbSEABED grid prefix (default gomex = Gulf of America/Mexico)
#   base_url      default https://csdms.colorado.edu/pub/data/dbSEABED
#   cache_dir     where the GeoTIFFs are stored (default dbseabed/)
#   grid          model grid.csv (default grid.csv)
#   output        benthic raster NetCDF to write (default benthic_habitat.nc)
#   keep_layers   comma list of layers to copy from an existing `output`/`keep_from`
#                 file (default coral_reef)
#   keep_from     file to copy keep_layers from (default: the existing output)
#   rock_type     habitat name for the rock layer (default hard_bottom)
#   min_cover     fractions below this are set to 0 (default 0.005)
# ===================================================================

const _DBSEABED_LAYERS = Dict(
    "gravel" => ("codaGVL_idw3d", "codaGVL_TotlSU"),
    "sand"   => ("codaSND_idw3d", "codaSND_TotlSU"),
    "mud"    => ("codaMUD_idw3d", "codaMUD_TotlSU"),
    "rock"   => ("rck_idw3d",     "rck_idw3d_TotlSU"),
)

"""
    read_geotiff(path) -> (A::Matrix{Float32} (lon, lat), lon_centers, lat_centers)

Minimal GeoTIFF reader for single-band, strip- or tile-organised rasters
(uncompressed, Deflate or Adobe-Deflate; little/big endian; Float32/64 and
integer samples) on a geographic grid described by ModelPixelScale +
ModelTiepoint. GDAL_NODATA values become NaN. Rows are returned south -> north.
"""
function read_geotiff(path::AbstractString)
    io = IOBuffer(read(path))
    bom = String(read(io, 2))
    le = bom == "II" || (bom == "MM" ? false : error("$path is not a TIFF file"))
    rd(T) = (v = read(io, T); le ? ltoh(v) : ntoh(v))
    magic = rd(UInt16)
    magic == 42 || error("$path: BigTIFF and other variants are not supported")
    seek(io, rd(UInt32))
    tags = Dict{Int,Any}()
    tsize = Dict(1 => 1, 2 => 1, 3 => 2, 4 => 4, 5 => 8, 6 => 1, 7 => 1, 8 => 2, 9 => 4, 10 => 8, 11 => 4, 12 => 8, 16 => 8)
    ttype = Dict(1 => UInt8, 3 => UInt16, 4 => UInt32, 6 => Int8, 8 => Int16, 9 => Int32, 11 => Float32, 12 => Float64, 16 => UInt64)
    for _ in 1:rd(UInt16)
        tag = Int(rd(UInt16)); typ = Int(rd(UInt16)); cnt = Int(rd(UInt32))
        nbytes = get(tsize, typ, 1) * cnt
        here = position(io)
        nbytes > 4 && seek(io, rd(UInt32))
        val = if typ == 2
            String(read(io, cnt))
        elseif haskey(ttype, typ)
            [rd(ttype[typ]) for _ in 1:cnt]
        elseif typ in (5, 10)                       # RATIONAL
            [Float64(rd(UInt32)) / Float64(rd(UInt32)) for _ in 1:cnt]
        else
            read(io, nbytes)
        end
        tags[tag] = val
        seek(io, here + 4)
    end
    W = Int(tags[256][1]); H = Int(tags[257][1])
    bits = Int(tags[258][1]); comp = Int(get(tags, 259, [1])[1])
    fmt = Int(get(tags, 339, [1])[1])
    get(tags, 277, [1])[1] == 1 || error("$path: only single-band rasters are supported")
    T = fmt == 3 ? (bits == 32 ? Float32 : Float64) :
        fmt == 2 ? (bits == 8 ? Int8 : bits == 16 ? Int16 : Int32) :
                   (bits == 8 ? UInt8 : bits == 16 ? UInt16 : UInt32)
    decode(bytes) = comp == 1 ? bytes :
                    comp in (8, 32946) ? transcode(ZlibDecompressor, bytes) :
                    error("$path: TIFF compression $comp not supported (use uncompressed or Deflate)")
    samples(bytes) = (v = reinterpret(T, bytes); le ? ltoh.(v) : ntoh.(v))
    pred = Int(get(tags, 317, [1])[1])
    pred == 1 || error("$path: TIFF predictor $pred not supported")

    raster = Matrix{Float64}(undef, W, H)              # (col, row), row 1 = top
    if haskey(tags, 273)                               # strips
        offs = tags[273]; cnts = tags[279]; rps = Int(get(tags, 278, [H])[1])
        for (s, (o, n)) in enumerate(zip(offs, cnts))
            seek(io, o); v = samples(decode(read(io, n)))
            r0 = (s - 1) * rps
            for k in 0:(min(rps, H - r0) * W - 1)
                raster[k % W + 1, r0 + k ÷ W + 1] = v[k + 1]
            end
        end
    else                                               # tiles
        tw = Int(tags[322][1]); th = Int(tags[323][1])
        offs = tags[324]; cnts = tags[325]; ntx = cld(W, tw)
        for (t, (o, n)) in enumerate(zip(offs, cnts))
            seek(io, o); v = samples(decode(read(io, n)))
            tx = (t - 1) % ntx; ty = (t - 1) ÷ ntx
            for k in 0:(tw * th - 1)
                c = tx * tw + k % tw + 1; r = ty * th + k ÷ tw + 1
                (c <= W && r <= H) && (raster[c, r] = v[k + 1])
            end
        end
    end
    nod = haskey(tags, 42113) ? tryparse(Float64, strip(replace(string(tags[42113]), '\0' => ""))) : nothing
    A = Matrix{Float32}(undef, W, H)
    @inbounds for r in 1:H, c in 1:W
        x = raster[c, r]
        A[c, r] = (nod !== nothing && x == nod) || !isfinite(x) ? NaN32 : Float32(x)
    end
    sx, sy = tags[33550][1], tags[33550][2]
    tie = tags[33922]                                  # (i, j, k, x, y, z) of pixel (i, j)
    x0 = tie[4] - tie[1] * sx; y0 = tie[5] + tie[2] * sy
    pixel_is_point = false
    if haskey(tags, 34735)                             # GTRasterTypeGeoKey (1025): 2 = PixelIsPoint
        gk = tags[34735]
        for q in 5:4:length(gk)
            gk[q] == 1025 && (pixel_is_point = gk[q+3] == 2)
        end
    end
    half = pixel_is_point ? 0.0 : 0.5
    lon = [x0 + (c - 1 + half) * sx for c in 1:W]
    lat = [y0 - (r - 1 + half) * sy for r in 1:H]     # top -> bottom
    return A[:, end:-1:1], lon, reverse(lat)            # south -> north
end

"""
    fetch_dbseabed(config_csv; base_dir=dirname(config_csv)) -> output NetCDF path

Download (cached) dbSEABED gravel/sand/mud/rock grids and write the model-grid
benthic habitat raster described at the top of this file.
"""
function fetch_dbseabed(config_csv::AbstractString; base_dir::AbstractString=dirname(abspath(config_csv)))
    cfg = _read_kv_config(config_csv)
    rel(p) = isabspath(p) ? p : joinpath(base_dir, p)
    region = _cfg(cfg, "region", "gomex")
    base_url = rstrip(_cfg(cfg, "base_url", "https://csdms.colorado.edu/pub/data/dbSEABED"), '/')
    cache = rel(_cfg(cfg, "cache_dir", "dbseabed")); mkpath(cache)
    grid = CSV.read(rel(_cfg(cfg, "grid", "grid.csv")), DataFrame)
    out = rel(_cfg(cfg, "output", "benthic_habitat.nc"))
    keep_from = rel(_cfg(cfg, "keep_from", _cfg(cfg, "output", "benthic_habitat.nc")))
    keep = filter(!isempty, lowercase.(strip.(split(_cfg(cfg, "keep_layers", "coral_reef"), ","))))
    rock_type = _cfg(cfg, "rock_type", "hard_bottom")
    min_cover = Float32(_cfgf(cfg, "min_cover", 0.005))

    tif(name) = begin
        f = joinpath(cache, "$(region)_$(name).tif")
        if !isfile(f)
            @info "dbSEABED: downloading $(basename(f))"
            write(f, _http_get("$base_url/$(basename(f))"))
        end
        f
    end
    g(name) = Float64(grid[grid.Name .== name, :Value][1])
    nx = Int(g("lonres")); ny = Int(g("latres")); cs = g("cellsize")
    lon0 = g("xllcorner"); lat0 = g("yulcorner") - ny * cs
    lon_edges = [lon0 + (i - 1) * cs for i in 1:(nx + 1)]
    lat_edges = [lat0 + (j - 1) * cs for j in 1:(ny + 1)]

    regridded = Dict{String,Matrix{Float32}}()
    hr = nothing
    for (cls, (val, unc)) in _DBSEABED_LAYERS, (key, nm) in ((cls, val), (cls * "_uncertainty", unc))
        A, lon, lat = read_geotiff(tif(nm))
        hr === nothing && (hr = build_hregrid(lon, lat, lon_edges, lat_edges))
        out_a = Array{Float32}(undef, nx, ny)
        _apply_h!(out_a, hr, A)
        regridded[key] = out_a ./ 100.0f0                 # percent -> fraction
    end

    layers = Dict{String,Matrix{Float32}}()
    rock = regridded["rock"]
    gs, ss, ms = regridded["gravel"], regridded["sand"], regridded["mud"]
    for (name, src) in (("gravel", gs), ("sand", ss), ("mud", ms))
        L = fill(0.0f0, nx, ny)
        @inbounds for i in eachindex(L)
            tot = gs[i] + ss[i] + ms[i]
            if isfinite(tot) && tot > 0
                r = isfinite(rock[i]) ? clamp(rock[i], 0.0f0, 1.0f0) : 0.0f0
                v = (1 - r) * src[i] / tot
                L[i] = v < min_cover ? 0.0f0 : v
            end
        end
        layers[name] = L
    end
    layers[rock_type] = map(x -> isfinite(x) && x >= min_cover ? clamp(x, 0.0f0, 1.0f0) : 0.0f0, rock)
    unc = Dict((n == "rock" ? rock_type : n) => map(x -> isfinite(x) ? x : NaN32, regridded[n * "_uncertainty"])
               for n in ("gravel", "sand", "mud", "rock"))

    # carry over other habitat layers (e.g. coral_reef) from an existing raster
    kept = Dict{String,Matrix{Float32}}()
    if isfile(keep_from) && !isempty(keep)
        NCDataset(keep_from) do ds
            for k in keep
                haskey(ds, k) || continue
                A = Float32.(coalesce.(Array(ds[k]), 0.0f0))
                size(A) == (nx, ny) || (@warn "keep layer $k has size $(size(A)) != model grid; skipped"; continue)
                kept[k] = A
            end
        end
    end

    tmp = out * ".tmp"
    isfile(tmp) && rm(tmp)
    NCDataset(tmp, "c") do ds
        ds.attrib["title"] = "Benthic habitat cover for SwimmingIndividuals"
        ds.attrib["source"] = "dbSEABED gridded surficial sediments ($(region)): gravel, sand, mud, exposed rock; $base_url"
        ds.attrib["references"] = "Jenkins, C.J. dbSEABED: an information processing system for marine substrates (INSTAAR, University of Colorado); grids distributed by CSDMS."
        ds.attrib["comment"] = "gravel+sand+mud = (1 - rock) x re-closed sediment shares; $rock_type = exposed rock fraction. *_uncertainty = dbSEABED total uncertainty (fraction), not a habitat layer."
        defDim(ds, "lon", nx); defDim(ds, "lat", ny)
        defVar(ds, "lon", [lon0 + (i - 0.5) * cs for i in 1:nx], ("lon",); attrib=["units" => "degrees_east"])
        defVar(ds, "lat", [lat0 + (j - 0.5) * cs for j in 1:ny], ("lat",); attrib=["units" => "degrees_north"])
        for (k, A) in merge(kept, layers)
            defVar(ds, k, A, ("lon", "lat"); deflatelevel=4, attrib=["units" => "1", "long_name" => "fractional cover of $k"])
        end
        for (k, A) in unc
            defVar(ds, "$(k)_uncertainty", A, ("lon", "lat"); deflatelevel=4, fillvalue=NaN32,
                   attrib=["units" => "1", "habitat_layer" => 0, "long_name" => "dbSEABED total uncertainty of $k"])
        end
    end
    mv(tmp, out; force=true)
    @info "dbSEABED habitat raster written to $out (layers: $(join(sort(collect(keys(merge(kept, layers)))), ", ")))"
    return out
end
