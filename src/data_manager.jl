# ===================================================================
# On-demand example data: download a prebuilt bundle, or build it locally
# ===================================================================
#
# Large example inputs (ocean forcing NetCDF) are not stored in the git
# repository. A data directory that holds such inputs carries a small
# `data_manifest.csv` (key,value) instead:
#
#   bundle   file name of the prebuilt archive (.tar.gz)
#   url      where to download it (one or more, separated by `;`; tried in order)
#   sha256   checksum of the archive (optional but recommended)
#   files    paths (relative to the data directory) the archive provides, `;`-separated
#   build    fallback command, run from the repository root, that recreates the
#            files from the original public sources (e.g. NOAA CEFI MOM6)
#
# Before a run, `ensure_data!` checks every input referenced by files.csv and the
# ocean-forcing mapping. For each missing file it looks for the nearest
# `data_manifest.csv` in that file's directory or its parents, then
#   1. downloads and unpacks the bundle (checksum verified), or, if that fails,
#   2. runs the build command (needs Python 3 with the packages listed in
#      tools/data_prep/requirements.txt, and network access).
#
# Environment variables:
#   SI_AUTO_DATA=0         never fetch or build automatically (error instead)
#   SI_DATA_BUILD=0        download only; do not fall back to building
#   SI_PYTHON=<exe>        Python used for builds (default: python3, then python)
#   SI_DATA_MIRROR=<url>   base URL tried before the manifest URLs (<mirror>/<bundle>)
# ===================================================================

const DATA_MANIFEST_NAME = "data_manifest.csv"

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

function _sha256_file(path)
    open(path) do io
        bytes2hex(SHA.sha256(io))
    end
end

"Download and unpack a manifest's bundle into its directory. Returns true on success."
function _download_bundle(man::Dict{String,String}, dir::AbstractString)
    bundle = get(man, "bundle", "")
    isempty(bundle) && return false
    urls = String.(_split_list(get(man, "url", "")))
    mirror = get(ENV, "SI_DATA_MIRROR", "")
    isempty(mirror) || pushfirst!(urls, rstrip(mirror, '/') * "/" * bundle)
    isempty(urls) && return false
    tmp = mktempdir()
    archive = joinpath(tmp, bundle)
    for url in urls
        try
            @info "Downloading example data bundle $bundle" url
            Downloads.download(String(url), archive)
            want = lowercase(get(man, "sha256", ""))
            if !isempty(want)
                got = _sha256_file(archive)
                got == want || error("checksum mismatch for $bundle (expected $want, got $got)")
            end
            out = joinpath(tmp, "x")
            open(archive) do io
                Tar.extract(GzipDecompressorStream(io), out)
            end
            for (root, _, fs) in walkdir(out), f in fs     # merge into the data directory
                rel = relpath(joinpath(root, f), out)
                dst = joinpath(dir, rel); mkpath(dirname(dst))
                mv(joinpath(root, f), dst; force=true)
            end
            rm(tmp; recursive=true, force=true)
            @info "Example data installed in $dir"
            return true
        catch err
            @warn "Could not obtain $bundle from $url: $(sprint(showerror, err))"
        end
    end
    rm(tmp; recursive=true, force=true)
    return false
end

function _python()
    p = get(ENV, "SI_PYTHON", "")
    isempty(p) || return p
    for c in ("python3", "python")
        Sys.which(c) === nothing || return c
    end
    return ""
end

"Run a manifest's build command from the repository root. Returns true on success."
function _build_bundle(man::Dict{String,String}, manifest_path::AbstractString)
    cmd = get(man, "build", "")
    isempty(cmd) && return false
    get(ENV, "SI_DATA_BUILD", "1") == "0" && return false
    py = _python()
    isempty(py) && (@warn "No Python found to build the example data (set SI_PYTHON)."; return false)
    root = normpath(joinpath(@__DIR__, ".."))
    args = Base.shell_split(cmd)
    args[1] in ("python", "python3") && (args[1] = py)
    @info "Building example data from the original public sources (this can take a while)" cmd
    try
        cd(root) do
            run(Cmd(args))
        end
        return true
    catch err
        @warn "Data build failed: $(sprint(showerror, err)). See $(manifest_path) and tools/data_prep/README.md."
        return false
    end
end

"""
    ensure_data!(files::DataFrame, scen_dir)

Make sure every input referenced by the scenario exists, fetching prebuilt data
bundles or building them from source when a `data_manifest.csv` describes them.
"""
function ensure_data!(files::DataFrame, scen_dir::AbstractString)
    missing_paths = filter(p -> !_exists(p), _referenced_inputs(files, scen_dir))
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
        ok = _download_bundle(man, dir)
        ok = ok && all(_exists, ps)
        ok || (ok = _build_bundle(man, mpath) && all(_exists, ps))
        ok || error("Example data under $dir are missing and could not be downloaded or built.\n" *
                    "Missing, e.g.: $(ps[1])\nSee $mpath for the bundle URL and the build command.")
    end
    return nothing
end

"""
    fetch_example_data(path="examples")

Download (or build) the data of every `data_manifest.csv` under `path` ahead of
time, e.g. before going offline or onto a compute node without internet.
"""
function fetch_example_data(path::AbstractString="examples")
    for (root, _, fs) in walkdir(path)
        DATA_MANIFEST_NAME in fs || continue
        mpath = joinpath(root, DATA_MANIFEST_NAME); man = _read_manifest(mpath)
        need = [joinpath(root, f) for f in _split_list(get(man, "files", ""))]
        all(_exists, need) && continue
        _download_bundle(man, root) && all(_exists, need) && continue
        _build_bundle(man, mpath) || @warn "Could not fetch data for $root"
    end
end
