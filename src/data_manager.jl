# ===================================================================
# On-demand example data: download missing ocean forcing from its source
# ===================================================================
#
# The full multi-year ocean forcing (NetCDF) is too large for git. Each example
# region instead ships a one-year default in its `forcing_1yr/` folder, so the
# examples run straight after cloning: the model repeats that year for every
# simulated year (see map_forcing_date). The full record goes in the region's
# `forcing/` folder, which git ignores, and is used whenever it is present.
#
# Inputs referenced under `forcing/` are resolved by `forcing_path`:
#   1. `forcing/<file>` if it exists (the full record);
#   2. otherwise `forcing_1yr/<file>` if it exists (the one-year default);
#   3. otherwise the file is downloaded (below).
# With SI_FULL_DATA=1, step 2 is skipped, so the full record is downloaded.
#
# A data directory that can download its inputs carries a small
# `data_manifest.csv` (key,value):
#
#   files    paths (relative to the data directory) that must exist, `;`-separated
#   fetch    command, run from the repository root, that downloads them from the
#            original public source (NOAA CEFI MOM6 on AWS Open Data):
#            Rscript tools/data_prep/get_example_data.R <data_dir>
#
# Before a run, `ensure_data!` checks every input referenced by files.csv and the
# ocean-forcing mapping. For each missing file it looks for the nearest
# `data_manifest.csv` in that file's directory or its parents and runs its fetch
# command (needs R with the packages curl, jsonlite and ncdf4, and internet
# access). Files already present are never downloaded again.
#
# Environment variables:
#   SI_FULL_DATA=1         download and use the full record instead of the one-year default
#   SI_AUTO_DATA=0         never download automatically (error instead)
#   SI_RSCRIPT=<exe>       Rscript used for downloads (default: Rscript on the PATH)
#   SI_PYTHON=<exe>        Python, for manifests whose command is a Python script
# ===================================================================

const DATA_MANIFEST_NAME = "data_manifest.csv"
const DEFAULT_FORCING_DIR = "forcing_1yr"
const _DEFAULT_FORCING_NOTED = Set{String}()

"""
    forcing_path(path) -> String

`path` itself if it exists. Otherwise, for a file in a `forcing/` folder whose
one-year default exists in the sibling `forcing_1yr/` folder, that default
(unless SI_FULL_DATA=1). Otherwise `path` unchanged.
"""
function forcing_path(path::AbstractString)
    (isfile(path) || get(ENV, "SI_FULL_DATA", "0") == "1") && return String(path)
    d = dirname(path)
    basename(d) == "forcing" || return String(path)
    region = dirname(d)
    alt = joinpath(region, DEFAULT_FORCING_DIR, basename(path))
    isfile(alt) || return String(path)
    key = normpath(abspath(region))
    if !(key in _DEFAULT_FORCING_NOTED)
        push!(_DEFAULT_FORCING_NOTED, key)
        @info "Using the one-year default ocean forcing in $(joinpath(region, DEFAULT_FORCING_DIR)); the model " *
              "repeats that year for every simulated year. For the full multi-year record, run " *
              "`Rscript tools/data_prep/get_example_data.R` from the repository root (needs R), or set SI_FULL_DATA=1."
    end
    return alt
end

function _read_manifest(path::AbstractString)
    m = Dict{String,String}()
    for (k, line) in enumerate(eachline(path))
        k == 1 && continue
        s = strip(line); isempty(s) && continue
        i = findfirst(',', s); i === nothing && continue
        m[lowercase(strip(s[1:i-1]))] = strip(strip(s[i+1:end]), '"')
    end
    return m
end

_split_list(s) = filter(!isempty, strip.(split(s, ';')))

"Nearest data_manifest.csv at or above `path` (up to 4 levels); `nothing` if none."
function _find_manifest(path::AbstractString)
    d = isdir(path) ? path : dirname(path)
    for _ in 1:5
        isempty(d) && (d = ".")
        f = joinpath(d, DATA_MANIFEST_NAME)
        isfile(f) && return abspath(f)
        p = dirname(abspath(d)); p == abspath(d) && break
        d = p
    end
    return nothing
end

_has_glob(p) = occursin('*', basename(p)) || occursin('?', basename(p))
_exists(p) = _has_glob(p) ? (isdir(dirname(p)) && !isempty(_resolve_glob(p))) : ispath(p)

"Every input path referenced by a resolved files table (Destination already scenario-joined)."
function _referenced_inputs(files::DataFrame, scen_dir::AbstractString)
    paths = String[]
    for r in eachrow(files)
        r.File in ("scen_dir", "res_dir") && continue
        push!(paths, string(r.Destination))
    end
    of = files[files.File .== "ocean_forcing", :Destination]
    if !isempty(of) && isfile(of[1])
        cfg = CSV.read(of[1], DataFrame; stringtype=String)
        cols = lowercase.(string.(names(cfg)))
        i = findfirst(==("file"), cols)
        if i !== nothing
            for f in cfg[!, i]
                (ismissing(f) || isempty(strip(string(f)))) && continue
                f = string(f)
                push!(paths, isabspath(f) ? f : joinpath(scen_dir, f))
            end
        end
    end
    return paths
end

"Rscript executable: SI_RSCRIPT, then Rscript on the PATH, then the one next to R_HOME."
function _rscript()
    p = get(ENV, "SI_RSCRIPT", "")
    isempty(p) || return p
    w = Sys.which("Rscript")
    w === nothing || return w
    rh = get(ENV, "R_HOME", "")
    if !isempty(rh)
        for c in (joinpath(rh, "bin", "Rscript"), joinpath(rh, "bin", "Rscript.exe"))
            isfile(c) && return c
        end
    end
    return ""
end

function _python()
    p = get(ENV, "SI_PYTHON", "")
    isempty(p) || return p
    for c in ("python3", "python")
        Sys.which(c) === nothing || return c
    end
    return ""
end

"Run a manifest's fetch command from the repository root. Returns true on success."
function _run_fetch(man::Dict{String,String}, manifest_path::AbstractString)
    cmd = get(man, "fetch", get(man, "build", ""))
    isempty(cmd) && return false
    args = Base.shell_split(cmd)
    if args[1] == "Rscript"
        r = _rscript()
        isempty(r) && (@warn "R is needed to download the example data: install R (https://cran.r-project.org) " *
                             "with the packages curl, jsonlite and ncdf4, or set SI_RSCRIPT."; return false)
        args[1] = r
    elseif args[1] in ("python", "python3")
        py = _python()
        isempty(py) && (@warn "No Python found to build the example data (set SI_PYTHON)."; return false)
        args[1] = py
    end
    root = normpath(joinpath(@__DIR__, ".."))
    @info "Downloading example data from the original public source (NOAA CEFI); this can take several minutes" cmd
    try
        cd(root) do
            run(Cmd(args))
        end
        return true
    catch err
        @warn "Example data download failed: $(sprint(showerror, err)). See $(manifest_path) and tools/data_prep/README.md."
        return false
    end
end

"""
    ensure_data!(files::DataFrame, scen_dir)

Make sure every input referenced by the scenario exists, downloading missing
ocean forcing from its public source when a `data_manifest.csv` describes it.
"""
function ensure_data!(files::DataFrame, scen_dir::AbstractString)
    missing_paths = filter(p -> !_exists(p) && !isfile(forcing_path(p)), _referenced_inputs(files, scen_dir))
    isempty(missing_paths) && return nothing
    groups = Dict{String,Vector{String}}()
    orphans = String[]
    for p in missing_paths
        m = _find_manifest(p)
        m === nothing ? push!(orphans, p) : push!(get!(groups, m, String[]), p)
    end
    isempty(orphans) || @warn "Input file(s) not found and no data_manifest.csv describes them:\n  " * join(orphans, "\n  ")
    for (mpath, ps) in groups
        if get(ENV, "SI_AUTO_DATA", "1") == "0"
            error("Missing example data ($(length(ps)) file(s), e.g. $(ps[1])). Automatic download is disabled " *
                  "(SI_AUTO_DATA=0); see $mpath.")
        end
        man = _read_manifest(mpath); dir = dirname(mpath)
        @info "$(length(ps)) input file(s) missing under $dir; fetching example data."
        ok = _run_fetch(man, mpath) && all(_exists, ps)
        ok || error("Example data under $dir are missing and could not be downloaded.\n" *
                    "Missing, e.g.: $(ps[1])\nRun the command in $mpath (needs R and internet access).")
    end
    return nothing
end

"""
    fetch_example_data(path="examples")

Download the data of every `data_manifest.csv` under `path` ahead of time,
e.g. before going offline or onto a compute node without internet.
"""
function fetch_example_data(path::AbstractString="examples")
    for (root, _, fs) in walkdir(path)
        DATA_MANIFEST_NAME in fs || continue
        mpath = joinpath(root, DATA_MANIFEST_NAME); man = _read_manifest(mpath)
        need = [joinpath(root, f) for f in _split_list(get(man, "files", ""))]
        all(_exists, need) && continue
        _run_fetch(man, mpath) && all(_exists, need) || @warn "Could not fetch data for $root"
    end
end
