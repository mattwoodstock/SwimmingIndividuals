# ===================================================================
# One-time environment setup
# ===================================================================
# Installs the package's dependencies at the versions pinned in Manifest.toml and
# prepares CUDA. Run it once after cloning, and again after pulling an update that
# changes Project.toml:
#   julia setup.jl
# run_scenario.jl and run_calibration.jl no longer re-resolve the environment on
# every run (which was slow and rewrote Manifest.toml); they call this file only
# when the environment cannot be loaded.
# ===================================================================
using Pkg
Pkg.activate(@__DIR__)
try
    Pkg.resolve()
catch err
    # Typically a registry has yanked a pinned build; a patch-level update replaces
    # only such pins and leaves everything else at the tested versions.
    @info "Pkg.resolve() could not keep every pinned version ($(sprint(showerror, err))); applying a patch-level update."
    Pkg.update(; level = Pkg.UPLEVEL_PATCH)
end
Pkg.instantiate()
Pkg.build("CUDA")
Pkg.precompile()
