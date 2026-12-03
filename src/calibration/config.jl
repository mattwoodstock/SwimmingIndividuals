# ===================================================================
# Calibration configuration: settings, parameters (priors), targets
# ===================================================================

const REPO_ROOT = normpath(joinpath(@__DIR__, "..", ".."))

"Resolve a path relative to `base` (absolute paths are returned unchanged)."
_rel(base, p) = isabspath(p) ? normpath(p) : normpath(joinpath(base, p))

"""
Parameter to estimate. `address` = "file:selector:column":
  file      a files.csv key (focal_trait, resource_trait, params, fisheries,
            envi_pref, benthic_pref, recruitment_env, reproduction, ...) or an
            alias: traits, resource, fishery, recruitment
  selector  value of the file's first column (e.g. a species or fishery name),
            or Column=Value pairs joined by & (e.g. species=Red Snapper&structure_type=platform);
            for params.csv, the parameter Name; `*` = every row
  column    the column to overwrite (params.csv: Value)
"""
struct CalParameter
    name::String
    file::String
    selector::String
    column::String
    prior::Distribution
    lower::Float64
    upper::Float64
    log_scale::Bool          # perturb on the log scale (positive parameters)
end

struct CalTarget
    name::String
    type::String             # see summaries.jl
    species::String
    fishery::String
    data::DataFrame
    weight::Float64
    options::Dict{String,String}
end

struct CalConfig
    calib_dir::String
    scenario_files::String   # absolute path of the scenario's files.csv
    output_dir::String
    n_particles::Int
    n_generations::Int
    alpha::Float64           # quantile for the next tolerance
    min_acceptance::Float64
    epsilon_target::Float64
    replicates::Int
    nts_schedule::Vector{Int}          # per generation (last value repeats); 0 = scenario value
    start_year::Union{Nothing,Int}
    output_dt::Union{Nothing,Int}
    backend::String                     # serial | local | slurm
    workers::Int
    threads::Int
    gpus::Vector{String}
    slurm_template::String
    slurm_poll_s::Int
    emulator::Bool
    emulator_pmin::Float64
    emulator_max_points::Int
    keep_outputs::Bool
    seed::Int
    max_simulations::Int
    parameters::Vector{CalParameter}
    targets::Vector{CalTarget}
end

const FILE_ALIASES = Dict("traits" => "focal_trait", "trait" => "focal_trait", "resource" => "resource_trait",
                          "resources" => "resource_trait", "fishery" => "fisheries", "recruitment" => "recruitment_env")

function _kv(path)
    df = CSV.read(path, DataFrame; stringtype=String, header=true)
    Dict(lowercase(strip(string(r[1]))) => (ismissing(r[2]) ? "" : strip(string(r[2]))) for r in eachrow(df))
end
_get(c, k, d) = (v = get(c, k, ""); isempty(v) ? d : v)
_ints(s) = isempty(strip(s)) ? Int[] : [parse(Int, strip(x)) for x in split(s, r"[;, ]+") if !isempty(strip(x))]

"""
Prior specification (parameters.csv columns prior, p1, p2, lower, upper):
  uniform(p1=min, p2=max) | loguniform(min, max) | normal(mean, sd) | lognormal(meanlog, sdlog)
  | beta(a, b) | gamma(shape, scale) ; lower/upper truncate (and bound the search).
"""
function _prior(kind, p1, p2, lo, hi)
    k = lowercase(kind)
    d = k == "uniform" ? Uniform(p1, p2) :
        k == "loguniform" ? LogUniform(p1, p2) :
        k == "normal" ? Normal(p1, p2) :
        k == "lognormal" ? LogNormal(p1, p2) :
        k == "beta" ? Beta(p1, p2) :
        k == "gamma" ? Gamma(p1, p2) : error("Unknown prior '$kind'")
    lo_d = isfinite(lo) ? lo : minimum(d); hi_d = isfinite(hi) ? hi : maximum(d)
    (isfinite(lo) || isfinite(hi)) && !(k in ("uniform", "loguniform")) && (d = truncated(d, lo_d, hi_d))
    return d, Float64(minimum(d)), Float64(maximum(d))
end

_num(x, d=NaN) = (x === missing || (x isa AbstractString && isempty(strip(x)))) ? d : (x isa Number ? Float64(x) : parse(Float64, strip(x)))

"""
    load_config(path) -> CalConfig
"""
function load_config(path::AbstractString)
    path = abspath(path); dir = dirname(path)
    c = _kv(path)
    files = _rel(REPO_ROOT, _get(c, "scenario", ""))
    isfile(files) || (files = _rel(dir, _get(c, "scenario", "")))
    isfile(files) || error("calibration.csv: scenario files.csv not found ($(get(c, "scenario", "")))")

    # parameters
    pdf = CSV.read(_rel(dir, _get(c, "parameters", "parameters.csv")), DataFrame; stringtype=String)
    params = CalParameter[]
    for r in eachrow(pdf)
        addr = strip(string(r.address)); parts = split(addr, ":"; limit=3)
        length(parts) == 3 || error("parameter address '$addr' must be file:selector:column")
        f = lowercase(strip(parts[1])); f = get(FILE_ALIASES, f, f)
        d, lo, hi = _prior(string(r.prior), _num(r.p1), _num(r.p2),
                           _num(:lower in propertynames(r) ? r.lower : missing, -Inf),
                           _num(:upper in propertynames(r) ? r.upper : missing, Inf))
        nm = (:name in propertynames(r) && !ismissing(r.name) && !isempty(strip(string(r.name)))) ? strip(string(r.name)) : addr
        logs = (:log_scale in propertynames(r)) && string(coalesce(r.log_scale, "0")) in ("1", "true")
        push!(params, CalParameter(nm, f, strip(parts[2]), strip(parts[3]), d, lo, hi, logs))
    end

    # targets
    tdf = CSV.read(_rel(dir, _get(c, "targets", "targets.csv")), DataFrame; stringtype=String)
    targets = CalTarget[]
    known = Set(names(tdf))
    for r in eachrow(tdf)
        ("enabled" in known && string(coalesce(r.enabled, "1")) in ("0", "false")) && continue
        opts = Dict{String,String}()
        if "options" in known && !ismissing(r.options)
            for kv in split(string(r.options), ";")
                isempty(strip(kv)) && continue
                k, v = split(kv, "="; limit=2); opts[lowercase(strip(k))] = strip(v)
            end
        end
        data = CSV.read(_rel(dir, string(r.data)), DataFrame; stringtype=String)
        rename!(data, lowercase.(names(data)))
        push!(targets, CalTarget(string(r.name), lowercase(strip(string(r.type))),
                                 "species" in known ? strip(string(coalesce(r.species, ""))) : "",
                                 "fishery" in known ? strip(string(coalesce(r.fishery, ""))) : "",
                                 data, "weight" in known ? _num(r.weight, 1.0) : 1.0, opts))
    end
    isempty(params) && error("No parameters to calibrate")
    isempty(targets) && error("No enabled targets")

    nts = _ints(_get(c, "nts_schedule", "0"))
    sy = _get(c, "start_year", ""); odt = _get(c, "output_dt", "")
    gpus = filter(!isempty, strip.(split(_get(c, "gpus", ""), r"[;, ]+")))
    CalConfig(dir, files, _rel(dir, _get(c, "output_dir", "results")),
              parse(Int, _get(c, "n_particles", "64")), parse(Int, _get(c, "n_generations", "6")),
              parse(Float64, _get(c, "alpha", "0.5")), parse(Float64, _get(c, "min_acceptance", "0.02")),
              parse(Float64, _get(c, "epsilon_target", "0")), parse(Int, _get(c, "replicates", "1")),
              isempty(nts) ? [0] : nts, isempty(sy) ? nothing : parse(Int, sy), isempty(odt) ? nothing : parse(Int, odt),
              lowercase(_get(c, "backend", "local")), parse(Int, _get(c, "workers", "4")), parse(Int, _get(c, "threads", "1")),
              gpus, _rel(dir, _get(c, "slurm_template", "slurm_template.sh")), parse(Int, _get(c, "slurm_poll_seconds", "60")),
              _get(c, "emulator", "1") in ("1", "true"), parse(Float64, _get(c, "emulator_pmin", "0.05")),
              parse(Int, _get(c, "emulator_max_points", "600")), _get(c, "keep_outputs", "0") in ("1", "true"),
              parse(Int, _get(c, "seed", "1")), parse(Int, _get(c, "max_simulations", "100000")),
              params, targets)
end
