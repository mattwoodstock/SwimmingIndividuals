# ===================================================================
# Fishery Zones & Time-Varying Spatial Closures
# ===================================================================
#
# Optional files.csv rows:
#   fishery_zones     NetCDF of named 2D zone masks on any lon/lat grid
#                     (1 = inside; fractional cover is accepted, >= 0.5 = inside),
#                     e.g. eez, tortugas_reserve, bajo_de_sico, oculina_hapc
#   fishery_closures  CSV of rules applied to those zones:
#                     fishery,zone,rule,start_date,end_date,months
#                     * fishery    fishery name (FisheryName) or * for all
#                     * rule       closed = no fishing inside the zone
#                                  only   = fishing only inside the zone
#                     * start_date / end_date  yyyy-mm-dd; blank = open-ended
#                     * months     semicolon list (e.g. 12;1;2) for seasonal
#                                  closures; blank = all months
#
# Each fishery's effective mask (lon x lat, 1 = fishable) is the AND of every
# active rule; it is rebuilt only when the set of active rules changes and is
# passed to the fishing kernel. This represents marine reserves, seasonal
# spawning-aggregation closures, EEZ / state-federal boundaries, and closures
# that start or end on a given date (e.g. a new MPA in year 5 of a run).
# ===================================================================

const FISHERY_ZONES = Ref{Any}(nothing)
const CURRENT_DATE = Ref{Date}(Date(2000, 1, 1))   # set by TimeStep! for date-aware modules

mutable struct FisheryZones
    zones::Dict{String,BitMatrix}
    rules::Vector{NamedTuple}
    cache::Dict{Int,Tuple{UInt64,Any}}
    ones_dev::Any
end

"""
    load_fishery_zones(files, grid, arch) -> FisheryZones or nothing
"""
function load_fishery_zones(files::DataFrame, grid::DataFrame, arch)
    has(lbl) = any(files.File .== lbl)
    (has("fishery_zones") || has("fishery_closures")) || return nothing
    path(lbl) = files[files.File .== lbl, :Destination][1]
    g(n) = Float64(grid[grid.Name .== n, :Value][1])
    nx = Int(g("lonres")); ny = Int(g("latres")); cs = g("cellsize")
    lon0 = g("xllcorner"); lat0 = g("yulcorner") - ny * cs
    lon_edges = [lon0 + (i - 1) * cs for i in 1:(nx + 1)]
    lat_edges = [lat0 + (j - 1) * cs for j in 1:(ny + 1)]

    zones = Dict{String,BitMatrix}()
    if has("fishery_zones")
        NCDataset(path("fishery_zones")) do ds
            hr = nothing
            for v in keys(ds)
                var = ds[v]
                kinds = [_classify_dim(ds, d) for d in dimnames(var)]
                (:lon in kinds && :lat in kinds && !(v in dimnames(var))) || continue
                (lowercase(v) in _LON_NAMES || lowercase(v) in _LAT_NAMES) && continue
                hr === nothing && (hr = build_hregrid(coalesce.(Array(_coord_var(ds, :lon, var)), NaN),
                                                      coalesce.(Array(_coord_var(ds, :lat, var)), NaN),
                                                      lon_edges, lat_edges))
                A = Float32.(coalesce.(Array(var), 0.0f0))
                kinds[1] == :lat && (A = permutedims(A))
                out = Array{Float32}(undef, nx, ny)
                _apply_h!(out, hr, A)
                m = map(x -> isfinite(x) && x >= 0.5f0, out)
                if !any(m)                          # site smaller than a cell: keep every cell it touches
                    m = map(x -> isfinite(x) && x > 0.0f0, out)
                    any(m) && @info "Fishery zone '$v' is smaller than a model cell; using the $(count(m)) cell(s) it overlaps."
                end
                zones[lowercase(v)] = m
            end
        end
    end

    rules = NamedTuple[]
    if has("fishery_closures")
        df = CSV.read(path("fishery_closures"), DataFrame; stringtype=String)
        col(r, k) = k in names(df) ? r[k] : missing
        for r in eachrow(df)
            z = lowercase(strip(string(col(r, "zone"))))
            haskey(zones, z) || error("fishery_closures: zone '$z' not found in fishery_zones (have: $(join(sort(collect(keys(zones))), ", ")))")
            ms = col(r, "months")
            months = (ms === missing || isempty(strip(string(ms)))) ? Int[] :
                     [parse(Int, strip(m)) for m in split(string(ms), r"[;, ]+") if !isempty(strip(m))]
            rule = lowercase(strip(string(col(r, "rule"))))
            rule in ("closed", "only") || error("fishery_closures: rule must be 'closed' or 'only' (got '$rule')")
            push!(rules, (fishery = strip(string(col(r, "fishery"))), zone = z, rule = rule,
                          start = _parse_date(col(r, "start_date")), stop = _parse_date(col(r, "end_date")),
                          months = months))
        end
    end
    @info "Fishery zones: $(length(zones)) zone(s) [$(join(sort(collect(keys(zones))), ", "))], $(length(rules)) closure rule(s)."
    return FisheryZones(zones, rules, Dict{Int,Tuple{UInt64,Any}}(),
                        array_type(arch)(ones(Float32, nx, ny)))
end

_rule_active(r, name, d::Date) =
    (r.fishery == "*" || lowercase(r.fishery) == "all" || r.fishery == name) &&
    (r.start === nothing || d >= r.start) && (r.stop === nothing || d <= r.stop) &&
    (isempty(r.months) || month(d) in r.months)

"""
    fishery_mask(model, fishery_id, fishery_name) -> device (lon, lat) Float32 mask

1 where the fishery may operate today, 0 where an active rule closes it.
"""
function fishery_mask(model, fishery_id::Int, name::AbstractString)
    fz = FISHERY_ZONES[]
    if fz === nothing
        nx, ny = size(model.capacities, 1), size(model.capacities, 2)
        return _ONES_MASK(model.arch, nx, ny)
    end
    d = CURRENT_DATE[]
    active = [k for (k, r) in enumerate(fz.rules) if _rule_active(r, name, d)]
    sig = hash(active)
    c = get(fz.cache, fishery_id, nothing)
    (c !== nothing && c[1] == sig) && return c[2]
    isempty(active) && (fz.cache[fishery_id] = (sig, fz.ones_dev); return fz.ones_dev)
    M = trues(size(first(values(fz.zones))))
    for k in active
        r = fz.rules[k]; Z = fz.zones[r.zone]
        r.rule == "closed" ? (M .&= .!Z) : (M .&= Z)
    end
    dev = array_type(model.arch)(Float32.(M))
    fz.cache[fishery_id] = (sig, dev)
    return dev
end

const _ONES_CACHE = Ref{Any}(nothing)
function _ONES_MASK(arch, nx, ny)
    c = _ONES_CACHE[]
    (c !== nothing && size(c) == (nx, ny)) && return c
    _ONES_CACHE[] = array_type(arch)(ones(Float32, nx, ny))
    return _ONES_CACHE[]
end
