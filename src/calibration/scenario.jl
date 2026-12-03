# ===================================================================
# Materialise a candidate scenario: overrides applied, everything else linked
# ===================================================================

_col(r, k::Symbol) = k in propertynames(r) ? r[k] : missing

"Base scenario manifest as a Dict File => absolute path, plus the scenario dir."
function base_manifest(files_csv::AbstractString)
    df = CSV.read(files_csv, DataFrame; stringtype=String)
    scen = df[df.File .== "scen_dir", :Destination][1]
    scen_abs = _rel(REPO_ROOT, scen)
    isdir(scen_abs) || (scen_abs = _rel(dirname(files_csv), scen))
    m = Dict{String,String}()
    for r in eachrow(df)
        r.File in ("scen_dir", "res_dir") && continue
        m[r.File] = _rel(scen_abs, r.Destination)
    end
    return m, scen_abs
end

_fmt(x::Real) = isinteger(x) && abs(x) < 1e15 ? string(Int(round(x))) : @sprintf("%.6g", x)

"Rows of `df` matched by a selector (first-column value, Col=Val&Col=Val, or *)."
function _select_rows(df::DataFrame, sel::AbstractString)
    sel == "*" && return collect(1:nrow(df))
    if occursin("=", sel)
        mask = trues(nrow(df))
        for cond in split(sel, "&")
            k, v = strip.(split(cond, "="; limit=2))
            col = findfirst(n -> lowercase(n) == lowercase(k), names(df))
            col === nothing && error("selector column '$k' not found")
            mask .&= [strip(string(coalesce(x, ""))) == v for x in df[!, col]]
        end
        return findall(mask)
    end
    return findall(x -> strip(string(coalesce(x, ""))) == sel, df[!, 1])
end

"""
    materialize(cfg, θ, run_dir; nts=0, seed=1) -> files.csv path

Write a runnable scenario in `run_dir` with parameter vector θ applied.
"""
function materialize(cfg::CalConfig, θ::AbstractVector, run_dir::AbstractString; nts::Int=0, seed::Int=1)
    mkpath(run_dir)
    man, scen = base_manifest(cfg.scenario_files)
    # group overrides by file
    edits = Dict{String,Vector{Tuple{CalParameter,Float64}}}()
    for (p, v) in zip(cfg.parameters, θ)
        push!(get!(edits, p.file, Tuple{CalParameter,Float64}[]), (p, v))
    end
    haskey(man, "params") || error("scenario has no params file")
    # run-control overrides go through params.csv
    get!(edits, "params", Tuple{CalParameter,Float64}[])

    local_files = Dict{String,String}()
    for (fkey, lst) in edits
        haskey(man, fkey) || error("parameter file key '$fkey' not in the scenario's files.csv")
        df = CSV.read(man[fkey], DataFrame; stringtype=String, types=String)
        rename!(df, [replace(n, '﻿' => "") for n in names(df)])
        if fkey == "params"
            setp = (name, val) -> begin
                i = findfirst(==(name), strip.(coalesce.(df.Name, "")))
                i === nothing ? push!(df, [n == "Name" ? name : n == "Value" ? val : "" for n in names(df)]) :
                                (df[i, :Value] = val)
                nothing
            end
            nts > 0 && setp("nts", string(nts))
            cfg.start_year !== nothing && setp("start_year", string(cfg.start_year))
            cfg.output_dt !== nothing && setp("output_dt", string(cfg.output_dt))
            setp("n_iter", string(cfg.replicates)); setp("plt_diags", "0"); setp("seed", string(seed))
            setp("checkpoint_every", "0"); setp("restart", "0")
        end
        for (p, v) in lst
            col = findfirst(n -> lowercase(n) == lowercase(p.column), names(df))
            if fkey == "params"
                rows = findall(x -> strip(string(coalesce(x, ""))) == p.selector, df.Name)
                col = findfirst(==("Value"), names(df))
            else
                rows = _select_rows(df, p.selector)
            end
            col === nothing && error("column '$(p.column)' not found in $(basename(man[fkey]))")
            isempty(rows) && error("selector '$(p.selector)' matched no rows in $(basename(man[fkey]))")
            for i in rows; df[i, col] = _fmt(v); end
        end
        out = joinpath(run_dir, basename(man[fkey]))
        CSV.write(out, df)
        local_files[fkey] = basename(out)
    end

    # ocean forcing mapping: rewrite its file paths as absolute
    if haskey(man, "ocean_forcing")
        of = CSV.read(man["ocean_forcing"], DataFrame; stringtype=String)
        of.file = [_rel(scen, f) for f in of.file]
        CSV.write(joinpath(run_dir, "ocean_forcing.csv"), of)
        local_files["ocean_forcing"] = "ocean_forcing.csv"
    end

    open(joinpath(run_dir, "files.csv"), "w") do io
        println(io, "File,Destination")
        println(io, "scen_dir,", run_dir)
        println(io, "res_dir,results")
        for (k, p) in sort(collect(man))
            println(io, k, ",", get(local_files, k, p))
        end
    end
    return joinpath(run_dir, "files.csv")
end

"Calendar date of an output iteration for a run directory (mirrors TimeStep!)."
function iteration_dates(run_files::AbstractString)
    man, _ = base_manifest(run_files)
    p = CSV.read(man["params"], DataFrame; stringtype=String, types=String)
    g(n, d) = (i = findfirst(==(n), strip.(coalesce.(p.Name, ""))); i === nothing ? d : strip(p[i, :Value]))
    start = DateTime(parse(Int, g("start_year", "2026")), parse(Int, g("start_month", "1")), parse(Int, g("start_day", "1")))
    dt = parse(Int, g("model_dt", "60")); spin = parse(Int, g("spinup", "0"))
    return it -> start + Minute(round(Int, (it - 1) * dt - spin))
end
