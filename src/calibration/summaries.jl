# ===================================================================
# Model outputs -> summary statistics -> discrepancy with field data
# ===================================================================
#
# Every target returns (D, n): D is a per-observation discrepancy (a mean squared
# standardised residual, or a deviance per category), n the number of
# observations used. The ABC distance is the weight-averaged D over targets.
#
# Target types (targets.csv `type`) and their data columns (case-insensitive):
#   length_at_age      age, mean_length[, sd]                     (mm; years)
#   maturity           length_lower, length_upper, prop_mature[, n]
#   weight_length      length, weight[, cv]                       (mm; g)
#   max_age            value[, sd]                                (years; 99th pct of model ages)
#   natural_mortality  value[, sd]                                (yr-1; model S+P+O)
#   index              year, value[, cv]                          (relative abundance/biomass)
#   landings, discards year, value[, cv]                          (t; fishery names in `fishery`)
#   length_comp        [year,] bin_lower, bin_upper, value        (proportions or counts)
#   age_comp           [year,] bin_lower, bin_upper, value        (years)
#   center_of_gravity  year, lon, lat[, sd_km]
#   depth_use          depth_lower, depth_upper, value | mean_depth[, sd]
#   habitat_use        [year,] value[, sd]                        (mean structure association 0-1)
#   occupancy          lon, lat, present[, year]                  (0/1 at stations)
#   diet               prey, value                                (diet proportions by prey name)
#
# Options (targets.csv `options`, "key=value;key=value"):
#   years=2015-2020  months=9;10;11  metric=biomass|abundance
#   length_min, length_max, lon_min, lon_max, lat_min, lat_max, depth_min, depth_max
#   sel_l50, sel_slope (logistic selectivity for indices / compositions)
#   catchability=estimate|<value> (index; default estimate = analytic MLE)
#   cv (default observation CV), sd, n_eff (compositions, diet; default 100), radius_km (occupancy)
# ===================================================================

struct RunOutputs
    ind::DataFrame          # agents: Species, X, Y, Z, Length, Abundance, Biomass, Age(days), Mature, StructureAssoc, run, ts, date
    fish::DataFrame         # fisheries: Name, Tonnage, DeadDiscard_Tonnage, run, ts, date
    mort::DataFrame         # species mortality time series
    diet::Dict{Tuple{Int,Int},Dict{Int,Float64}}   # (run, ts) -> prey index => biomass eaten by focal sp (keyed later)
    diet_files::Vector{Tuple{Int,Int,String}}
    species::Vector{String} # focal species names (index = Species column)
    prey_names::Vector{String}
    dates::Function
end

# Reads selected columns of an output table written as CSV or as HDF5 (one dataset
# per column; params.csv `output_format`).
function read_output_table(path::AbstractString, cols)
    endswith(path, ".h5") || return CSV.read(path, DataFrame; select=cols)
    h5open(path, "r") do f
        DataFrame([c => read(f[string(c)]) for c in cols if haskey(f, string(c))])
    end
end

function load_outputs(run_files::AbstractString)
    res = joinpath(dirname(run_files), "results")
    dates = iteration_dates(run_files)
    man, _ = base_manifest(run_files)
    sp = String.(CSV.read(man["focal_trait"], DataFrame; stringtype=String).SpeciesLong)
    rs = String.(CSV.read(man["resource_trait"], DataFrame; stringtype=String).SpeciesLong)
    readall(dir, rx, cols) = begin
        out = DataFrame()
        isdir(dir) || return out
        for f in readdir(dir)
            m = match(rx, f); m === nothing && continue
            d = read_output_table(joinpath(dir, f), cols)
            d.run .= parse(Int, m[1]); d.ts .= parse(Int, m[2])
            append!(out, d; cols=:union)
        end
        nrow(out) > 0 && (out.date = dates.(out.ts))
        out
    end
    ind = readall(joinpath(res, "Individual"), r"^IndividualResults_(\d+)_(\d+)\.(?:csv|h5)$",
                  [:Species, :X, :Y, :Z, :Length, :Abundance, :Biomass, :Age, :Mature, :StructureAssoc])
    fish = readall(joinpath(res, "Fishery"), r"^FisheryResults_(\d+)-(\d+)\.csv$",
                   [:Name, :Tonnage, :DeadDiscard_Tonnage])
    mort = DataFrame()
    pdir = joinpath(res, "Population")
    if isdir(pdir)
        for f in readdir(pdir)
            startswith(f, "MortalityTimeSeries_") || continue
            d = CSV.read(joinpath(pdir, f), DataFrame); d.date = dates.(d.iteration); append!(mort, d; cols=:union)
        end
    end
    dfiles = Tuple{Int,Int,String}[]
    if isdir(pdir)
        for f in readdir(pdir)
            m = match(r"^Population_Results_(\d+)_(\d+)\.h5$", f)
            m === nothing || push!(dfiles, (parse(Int, m[1]), parse(Int, m[2]), joinpath(pdir, f)))
        end
    end
    RunOutputs(ind, fish, mort, Dict{Tuple{Int,Int},Dict{Int,Float64}}(), dfiles, sp, vcat(sp, rs), dates)
end

# ------------------------------------------------------------------ helpers
_opt(t::CalTarget, k, d) = get(t.options, k, d)
_optf(t::CalTarget, k, d) = (v = get(t.options, k, ""); isempty(v) ? d : parse(Float64, v))
_col(df::DataFrame, k, d) = k in names(df) ? [ismissing(x) ? d : (x isa AbstractString ? (isempty(strip(x)) ? d : parse(Float64, x)) : Float64(x)) for x in df[!, k]] : fill(d, nrow(df))
_scol(df::DataFrame, k) = k in names(df) ? [strip(string(coalesce(x, ""))) for x in df[!, k]] : fill("", nrow(df))

function _years(t::CalTarget)
    y = _opt(t, "years", "")
    isempty(y) && return nothing
    a, b = occursin("-", y) ? parse.(Int, split(y, "-")) : (parse(Int, y), parse(Int, y))
    return a:b
end
_months(t::CalTarget) = (m = _opt(t, "months", ""); isempty(m) ? nothing : Set(parse.(Int, split(m, r"[;, ]+"))))

function _species_index(o::RunOutputs, t::CalTarget)
    i = findfirst(==(t.species), o.species)
    i === nothing && error("target '$(t.name)': species '$(t.species)' is not a focal species ($(join(o.species, ", ")))")
    return i
end

"Agent rows for the target species after time / space / size filters, with weights."
function _agents(o::RunOutputs, t::CalTarget)
    d = o.ind
    nrow(d) == 0 && return d, Float64[]
    m = d.Species .== _species_index(o, t)
    yr = _years(t); mo = _months(t)
    yr === nothing || (m .&= year.(d.date) .∈ Ref(yr))
    mo === nothing || (m .&= month.(d.date) .∈ Ref(mo))
    for (k, c, f) in (("length_min", :Length, >=), ("length_max", :Length, <=), ("lon_min", :X, >=), ("lon_max", :X, <=),
                      ("lat_min", :Y, >=), ("lat_max", :Y, <=), ("depth_min", :Z, >=), ("depth_max", :Z, <=))
        v = _optf(t, k, NaN); isnan(v) || (m .&= f.(d[!, c], v))
    end
    s = d[m, :]
    w = lowercase(_opt(t, "metric", "abundance")) == "biomass" ? Float64.(s.Biomass) : Float64.(s.Abundance)
    l50 = _optf(t, "sel_l50", NaN)
    isnan(l50) || (w .*= 1 ./ (1 .+ exp.(-_optf(t, "sel_slope", 0.05) .* (s.Length .- l50))))
    return s, w
end

const MISSING_PENALTY = 25.0   # (5 sd)^2 per observation the model cannot produce

_chi2(obs, pred, sd) = begin
    r = [(isfinite(p) ? ((o - p) / s)^2 : MISSING_PENALTY) for (o, p, s) in zip(obs, pred, sd)]
    (mean(r), length(r))
end

function _multinomial_dev(pobs, pmod, neff)
    pobs = pobs ./ max(sum(pobs), 1e-12); pmod = max.(pmod ./ max(sum(pmod), 1e-12), 1e-6)
    dev = 2 * neff * sum(po > 0 ? po * log(po / pm) : 0.0 for (po, pm) in zip(pobs, pmod))
    (dev / length(pobs), length(pobs))
end

_binom_dev(y, n, p) = begin
    p = clamp(p, 1e-4, 1 - 1e-4); yy = clamp(y, 0, n)
    2 * ((yy > 0 ? yy * log(yy / (n * p)) : 0.0) + (n - yy > 0 ? (n - yy) * log((n - yy) / (n * (1 - p))) : 0.0))
end

# ------------------------------------------------------------------ target types
function discrepancy(o::RunOutputs, t::CalTarget)
    T = t.type; d = t.data
    if T == "length_at_age"
        s, w = _agents(o, t)
        ages = _col(d, "age", NaN); obs = _col(d, "mean_length", NaN)
        sd = _col(d, "sd", _optf(t, "sd", 0.1 * mean(filter(isfinite, obs))))
        a = floor.(Int, s.Age ./ 365.25)
        pred = [(k = a .== Int(floor(x)); sum(w[k]) > 0 ? sum(w[k] .* s.Length[k]) / sum(w[k]) : NaN) for x in ages]
        return _chi2(obs, pred, sd)
    elseif T == "maturity"
        s, w = _agents(o, t)
        lo = _col(d, "length_lower", NaN); hi = _col(d, "length_upper", NaN)
        po = _col(d, "prop_mature", NaN); n = _col(d, "n", _optf(t, "n_eff", 50.0))
        devs = Float64[]
        for i in eachindex(lo)
            k = (s.Length .>= lo[i]) .& (s.Length .< hi[i])
            pm = sum(w[k]) > 0 ? sum(w[k] .* s.Mature[k]) / sum(w[k]) : NaN
            push!(devs, isfinite(pm) ? _binom_dev(po[i] * n[i], n[i], pm) : MISSING_PENALTY)   # ~chi2(1) per bin
        end
        return (mean(devs), length(devs))
    elseif T == "weight_length"
        s, w = _agents(o, t)
        L = _col(d, "length", NaN); W = _col(d, "weight", NaN); cv = _col(d, "cv", _optf(t, "cv", 0.1))
        mw = s.Biomass ./ max.(s.Abundance, 1)              # mean individual weight (g)
        pred = Float64[]
        for l in L
            k = abs.(s.Length .- l) .<= max(0.05 * l, 5)
            push!(pred, sum(w[k]) > 0 ? sum(w[k] .* mw[k]) / sum(w[k]) : NaN)
        end
        σ = sqrt.(log.(1 .+ cv .^ 2))
        r = [isfinite(p) && p > 0 ? ((log(o) - log(p)) / sg)^2 : MISSING_PENALTY for (o, p, sg) in zip(W, pred, σ)]
        return (mean(r), length(r))
    elseif T == "max_age"
        s, w = _agents(o, t)
        nrow(s) == 0 && return (MISSING_PENALTY, 1)
        ages = s.Age ./ 365.25
        p = sortperm(ages); cw = cumsum(w[p]) ./ sum(w)
        a99 = ages[p][findfirst(>=(0.99), cw)]
        return _chi2(_col(d, "value", NaN), [a99], _col(d, "sd", _optf(t, "sd", 2.0)))
    elseif T == "natural_mortality"
        m = o.mort
        nrow(m) == 0 && return (MISSING_PENALTY, 1)
        k = m.species .== _species_index(o, t)
        yr = _years(t); yr === nothing || (k .&= year.(m.date) .∈ Ref(yr))
        pred = mean(m.S[k] .+ m.P[k] .+ m.O[k])
        return _chi2(_col(d, "value", NaN), [pred], _col(d, "sd", _optf(t, "sd", 0.05)))
    elseif T == "index"
        s, w = _agents(o, t)
        yrs = Int.(_col(d, "year", NaN)); obs = _col(d, "value", NaN); cv = _col(d, "cv", _optf(t, "cv", 0.3))
        sy = year.(s.date)
        # mean over output times within each year (per replicate run, then averaged)
        pred = Float64[]
        for y in yrs
            k = sy .== y
            if !any(k); push!(pred, NaN); continue; end
            tot = Dict{Tuple{Int,Int},Float64}()
            for (r, ts, ww) in zip(s.run[k], s.ts[k], w[k]); tot[(r, ts)] = get(tot, (r, ts), 0.0) + ww; end
            push!(pred, mean(values(tot)))
        end
        σ = sqrt.(log.(1 .+ cv .^ 2))
        ok = isfinite.(pred) .& (pred .> 0) .& (obs .> 0)
        any(ok) || return (MISSING_PENALTY, length(obs))
        q = _opt(t, "catchability", "estimate")
        lq = q == "estimate" ? sum((log.(obs[ok]) .- log.(pred[ok])) ./ σ[ok] .^ 2) / sum(1 ./ σ[ok] .^ 2) : log(parse(Float64, q))
        r = [ok[i] ? ((log(obs[i]) - lq - log(pred[i])) / σ[i])^2 : MISSING_PENALTY for i in eachindex(obs)]
        return (mean(r), length(r))
    elseif T in ("landings", "discards")
        f = o.fish
        nrow(f) == 0 && return (MISSING_PENALTY, nrow(d))
        names_ = Set(strip.(split(t.fishery, r"[;,]")))
        k = [n in names_ for n in f.Name]
        col = T == "landings" ? f.Tonnage : f.DeadDiscard_Tonnage
        yrs = Int.(_col(d, "year", NaN)); obs = _col(d, "value", NaN); cv = _col(d, "cv", _optf(t, "cv", 0.2))
        pred = Float64[]
        for y in yrs
            kk = k .& (year.(f.date) .== y)
            if !any(kk); push!(pred, NaN); continue; end
            # cumulative within the year: last output per (run, fishery), summed over fisheries, mean over runs
            byrun = Dict{Int,Float64}()
            for r in unique(f.run[kk])
                rr = kk .& (f.run .== r)
                byrun[r] = sum(maximum(col[rr .& (f.Name .== n)]; init=0.0) for n in names_)
            end
            push!(pred, mean(values(byrun)))
        end
        σ = sqrt.(log.(1 .+ cv .^ 2))
        r = [isfinite(p) ? ((log(max(ob, 1e-6)) - log(max(p, 1e-6))) / sg)^2 : MISSING_PENALTY for (ob, p, sg) in zip(obs, pred, σ)]
        return (mean(r), length(r))
    elseif T in ("length_comp", "age_comp")
        s, w = _agents(o, t)
        x = T == "length_comp" ? Float64.(s.Length) : s.Age ./ 365.25
        lo = _col(d, "bin_lower", NaN); hi = _col(d, "bin_upper", NaN); v = _col(d, "value", 0.0)
        yrs = "year" in names(d) ? Int.(_col(d, "year", 0)) : zeros(Int, nrow(d))
        neff = _optf(t, "n_eff", 100.0)
        Ds = Float64[]; N = 0
        for y in unique(yrs)
            rows = findall(==(y), yrs)
            k = y == 0 ? trues(length(x)) : (year.(s.date) .== y)
            pm = [sum(w[k .& (x .>= lo[i]) .& (x .< hi[i])]) for i in rows]
            if sum(pm) <= 0; push!(Ds, MISSING_PENALTY); N += length(rows); continue; end
            D, n = _multinomial_dev(v[rows], pm, neff); push!(Ds, D); N += n
        end
        return (mean(Ds), N)
    elseif T == "center_of_gravity"
        s, w = _agents(o, t)
        yrs = Int.(_col(d, "year", NaN)); lon = _col(d, "lon", NaN); lat = _col(d, "lat", NaN)
        sd = _col(d, "sd_km", _optf(t, "sd", 25.0))
        r = Float64[]
        for (i, y) in enumerate(yrs)
            k = year.(s.date) .== y
            if sum(w[k]) <= 0; push!(r, MISSING_PENALTY); continue; end
            mx = sum(w[k] .* s.X[k]) / sum(w[k]); my = sum(w[k] .* s.Y[k]) / sum(w[k])
            dkm = 111.32 * sqrt(((mx - lon[i]) * cosd(lat[i]))^2 + (my - lat[i])^2)
            push!(r, (dkm / sd[i])^2)
        end
        return (mean(r), length(r))
    elseif T == "depth_use"
        s, w = _agents(o, t)
        if "mean_depth" in names(d)
            pred = sum(w) > 0 ? sum(w .* s.Z) / sum(w) : NaN
            return _chi2(_col(d, "mean_depth", NaN), [pred], _col(d, "sd", _optf(t, "sd", 10.0)))
        end
        lo = _col(d, "depth_lower", NaN); hi = _col(d, "depth_upper", NaN)
        pm = [sum(w[(s.Z .>= lo[i]) .& (s.Z .< hi[i])]) for i in eachindex(lo)]
        sum(pm) <= 0 && return (MISSING_PENALTY, length(lo))
        return _multinomial_dev(_col(d, "value", 0.0), pm, _optf(t, "n_eff", 100.0))
    elseif T == "habitat_use"
        s, w = _agents(o, t)
        obs = _col(d, "value", NaN); sd = _col(d, "sd", _optf(t, "sd", 0.1))
        if "year" in names(d)
            pred = [(k = year.(s.date) .== y; sum(w[k]) > 0 ? sum(w[k] .* s.StructureAssoc[k]) / sum(w[k]) : NaN) for y in Int.(_col(d, "year", 0))]
        else
            pred = [sum(w) > 0 ? sum(w .* s.StructureAssoc) / sum(w) : NaN]
        end
        return _chi2(obs, pred, sd)
    elseif T == "occupancy"
        s, w = _agents(o, t)
        lon = _col(d, "lon", NaN); lat = _col(d, "lat", NaN); pres = _col(d, "present", 0.0)
        yrs = "year" in names(d) ? Int.(_col(d, "year", 0)) : zeros(Int, nrow(d))
        rad = _optf(t, "radius_km", 10.0)
        devs = Float64[]
        for i in eachindex(lon)
            k = yrs[i] == 0 ? trues(nrow(s)) : (year.(s.date) .== yrs[i])
            dkm = 111.32 .* sqrt.(((s.X[k] .- lon[i]) .* cosd(lat[i])) .^ 2 .+ (s.Y[k] .- lat[i]) .^ 2)
            # fraction of output snapshots with the species present near the station
            snaps = unique(zip(s.run[k], s.ts[k]))
            near = Set(zip(s.run[k][dkm .<= rad], s.ts[k][dkm .<= rad]))
            p = isempty(snaps) ? 0.0 : length(near) / length(snaps)
            push!(devs, _binom_dev(pres[i], 1.0, p))
        end
        return (mean(devs), length(devs))
    elseif T == "diet"
        spi = _species_index(o, t)
        tot = zeros(length(o.prey_names))
        yr = _years(t)
        for (r, ts, f) in o.diet_files
            yr === nothing || (year(o.dates(ts)) in yr) || continue
            D = h5open(f, "r") do h; read(h, "Diet"); end          # [lon,lat,depth,pred,prey,pred_bin]
            spi <= size(D, 4) || continue
            tot .+= vec(sum(D[:, :, :, spi, 1:min(end, length(tot)), :]; dims=(1, 2, 3, 5)))[1:length(tot)]
        end
        prey = _scol(d, "prey"); v = _col(d, "value", 0.0)
        idx = [findfirst(==(p), o.prey_names) for p in prey]
        any(isnothing, idx) && error("target '$(t.name)': unknown prey $(prey[isnothing.(idx)]) (known: $(join(o.prey_names, ", ")))")
        sum(tot) <= 0 && return (MISSING_PENALTY, length(v))
        return _multinomial_dev(v, tot[idx], _optf(t, "n_eff", 100.0))
    end
    error("Unknown target type '$T' (target $(t.name))")
end

"Model value(s) for a target, for plotting fits (time series and scalar targets)."
function predicted_series(o::RunOutputs, t::CalTarget)
    T = t.type
    if T in ("index", "landings", "discards", "length_at_age")
        # re-use discrepancy internals by evaluating with unit sd and reading predictions is
        # not possible cheaply; recompute the series directly
        if T == "length_at_age"
            s, w = _agents(o, t); a = floor.(Int, s.Age ./ 365.25)
            ages = _col(t.data, "age", NaN)
            return ages, [(k = a .== Int(floor(x)); sum(w[k]) > 0 ? sum(w[k] .* s.Length[k]) / sum(w[k]) : NaN) for x in ages]
        end
        yrs = Int.(_col(t.data, "year", NaN))
        if T == "index"
            s, w = _agents(o, t); sy = year.(s.date)
            return yrs, [(k = sy .== y; any(k) ? sum(w[k]) / length(unique(zip(s.run[k], s.ts[k]))) : NaN) for y in yrs]
        end
        f = o.fish; names_ = Set(strip.(split(t.fishery, r"[;,]")))
        col = T == "landings" ? f.Tonnage : f.DeadDiscard_Tonnage
        return yrs, [(kk = [n in names_ for n in f.Name] .& (year.(f.date) .== y); any(kk) ? maximum(col[kk]) : NaN) for y in yrs]
    end
    return nothing
end
