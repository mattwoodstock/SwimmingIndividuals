# ===================================================================
# Running candidate scenarios: serial, local parallel (Distributed), SLURM
# ===================================================================

const _CFG_CACHE = Dict{String,CalConfig}()
_cached_config(path) = get!(() -> load_config(path), _CFG_CACHE, abspath(path))

"""
    evaluate_run(config_path, run_dir) -> distance

Run the scenario in `run_dir` (already materialised), compare its outputs with
every target, write `discrepancy.csv` and `distance.txt`, and return the ABC
distance. Failed runs return Inf. Used by every backend (and by SLURM tasks).
"""
function evaluate_run(config_path::AbstractString, run_dir::AbstractString; keep::Union{Nothing,Bool}=nothing)
    cfg = _cached_config(config_path)
    files = joinpath(run_dir, "files.csv")
    ok = true
    try
        setup_and_run_model(files)
    catch err
        ok = false
        open(joinpath(run_dir, "error.txt"), "w") do io; showerror(io, err, catch_backtrace()); end
    end
    Ds = fill(MISSING_PENALTY, length(cfg.targets)); ns = ones(Int, length(cfg.targets))
    if ok
        o = try load_outputs(files) catch err
            open(joinpath(run_dir, "error.txt"), "w") do io; showerror(io, err); end; nothing
        end
        if o !== nothing
            for (k, t) in enumerate(cfg.targets)
                try
                    Ds[k], ns[k] = discrepancy(o, t)
                catch err
                    @warn "Target $(t.name) failed in $run_dir: $err"
                end
            end
        end
    end
    w = [t.weight for t in cfg.targets]
    dist = ok ? sum(w .* Ds) / sum(w) : Inf
    CSV.write(joinpath(run_dir, "discrepancy.csv"),
              DataFrame(target=[t.name for t in cfg.targets], D=Ds, n=ns, weight=w))
    write(joinpath(run_dir, "distance.txt"), string(dist))
    if !something(keep, cfg.keep_outputs)
        rm(joinpath(run_dir, "results"); recursive=true, force=true)
    end
    return dist
end

"Read a finished run's distance and per-target discrepancies (Inf / penalties if missing)."
function read_result(run_dir, n_targets)
    f = joinpath(run_dir, "distance.txt")
    isfile(f) || return Inf, fill(MISSING_PENALTY, n_targets)
    d = parse(Float64, strip(read(f, String)))
    D = CSV.read(joinpath(run_dir, "discrepancy.csv"), DataFrame).D
    return d, Float64.(D)
end

# ------------------------------------------------------------------ local workers
function _ensure_workers(cfg::CalConfig)
    have = nprocs() > 1 ? nworkers() : 0
    need = cfg.workers - have
    need <= 0 && return
    flags = `--project=$(REPO_ROOT) -t $(cfg.threads)`
    for k in 1:need
        env = isempty(cfg.gpus) ? Pair{String,String}[] : ["CUDA_VISIBLE_DEVICES" => cfg.gpus[mod1(have + k, length(cfg.gpus))]]
        addprocs(1; exeflags=flags, env=env)
    end
    Distributed.remotecall_eval(Main, workers(), :(using SwimmingIndividuals))
end

"""
    run_batch(cfg, config_path, run_dirs) -> Vector{Float64}

Evaluate materialised run directories with the configured backend.
"""
function run_batch(cfg::CalConfig, config_path::AbstractString, run_dirs::Vector{String})
    if cfg.backend == "serial" || cfg.workers <= 1
        return [evaluate_run(config_path, d) for d in run_dirs]
    elseif cfg.backend == "local"
        _ensure_workers(cfg)
        return pmap(d -> Main.SwimmingIndividuals.Calibration.evaluate_run(config_path, d), run_dirs)
    elseif cfg.backend == "slurm"
        return _run_slurm(cfg, config_path, run_dirs)
    end
    error("Unknown backend '$(cfg.backend)' (serial, local, slurm)")
end

# ------------------------------------------------------------------ SLURM
const DEFAULT_SLURM_TEMPLATE = raw"""
#!/bin/bash
#SBATCH --job-name=si_calib
#SBATCH --array=1-{{NJOBS}}%{{MAXPAR}}
#SBATCH --cpus-per-task={{THREADS}}
#SBATCH --time=24:00:00
#SBATCH --output={{LOGDIR}}/task_%a.out
# Add partition / account / GPU lines for your cluster here, e.g.
# #SBATCH --partition=gpu
# #SBATCH --gres=gpu:1
RUN_DIR=$(sed -n "${SLURM_ARRAY_TASK_ID}p" {{JOBLIST}})
julia --project={{ROOT}} -t {{THREADS}} -e 'using SwimmingIndividuals; SwimmingIndividuals.Calibration.evaluate_run(ARGS[1], ARGS[2])' {{CONFIG}} "$RUN_DIR"
"""

function _run_slurm(cfg::CalConfig, config_path, run_dirs)
    batch = joinpath(dirname(run_dirs[1]), "slurm_" * Dates.format(now(), "yyyymmddHHMMSS"))
    mkpath(joinpath(batch, "logs"))
    joblist = joinpath(batch, "jobs.txt"); write(joblist, join(run_dirs, "\n") * "\n")
    tmpl = isfile(cfg.slurm_template) ? read(cfg.slurm_template, String) : DEFAULT_SLURM_TEMPLATE
    script = replace(tmpl, "{{NJOBS}}" => string(length(run_dirs)), "{{MAXPAR}}" => string(max(cfg.workers, 1)),
                     "{{THREADS}}" => string(cfg.threads), "{{LOGDIR}}" => joinpath(batch, "logs"),
                     "{{JOBLIST}}" => joblist, "{{ROOT}}" => REPO_ROOT, "{{CONFIG}}" => abspath(config_path))
    sp = joinpath(batch, "array.sh"); write(sp, script)
    @info "Submitting $(length(run_dirs)) SLURM array tasks ($sp)"
    jobid = strip(read(`sbatch --parsable $sp`, String))
    jobid = split(jobid, ";")[1]
    while true
        all(isfile(joinpath(d, "distance.txt")) for d in run_dirs) && break
        sleep(cfg.slurm_poll_s)
        # job finished (or was killed) but some tasks never wrote a result: treat them as failed
        queued = try strip(read(`squeue -h -j $jobid -o %i`, String)) catch; "?" end
        if isempty(queued)
            sleep(5)
            missing_ = count(d -> !isfile(joinpath(d, "distance.txt")), run_dirs)
            missing_ > 0 && @warn "SLURM job $jobid ended with $missing_ task(s) without a result (see $(joinpath(batch, "logs"))); they count as failed runs"
            break
        end
    end
    return [read_result(d, length(cfg.targets))[1] for d in run_dirs]
end
