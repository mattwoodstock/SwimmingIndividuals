# ===================================================================
# Scenario Execution Script
# ===================================================================
# Usage from the terminal (in the root directory of your project):
#   julia run_scenario.jl
#   OR
#   julia run_scenario.jl examples/Mackerel
#   OR (alternative config inside the scenario directory)
#   julia run_scenario.jl examples/SEDAR/GulfOfMexico/RedSnapper files_no_closures.csv
# ===================================================================

# 1. Activate the local package environment. Dependencies are installed once with
#    `julia setup.jl`; it runs automatically here only if the package cannot load.
using Pkg
Pkg.activate(@__DIR__)
try
    @eval using SwimmingIndividuals
catch err
    @info "Setting up the package environment (first run or changed dependencies)..." exception = err
    include(joinpath(@__DIR__, "setup.jl"))
    @eval using SwimmingIndividuals
end

"""
    run_scenario(target_dir::String)

Checks the targeted directory (or the root directory) for the configuration 
file and executes the model.
"""
function run_scenario(target_dir::String, config_name::String="files.csv")
    @info "Initializing simulation setup..."
    
    # Check if the scenario's configuration (default files.csv) exists inside the targeted directory
    dir_config = joinpath(target_dir, config_name)
    
    # Check if there is a global files.csv in the root directory (your current setup)
    root_config = "files.csv"
    
    config_to_use = ""

    if isfile(dir_config)
        @info "Found configuration inside scenario directory: $dir_config"
        config_to_use = dir_config
    elseif isfile(root_config)
        @info "Found root configuration file: $root_config. Using this to point to $target_dir."
        config_to_use = root_config
    else
        @error "Could not find a 'files.csv' configuration file in '$target_dir' or the root directory."
        return
    end

    try
        @info "Executing setup_and_run_model with $config_to_use..."
        setup_and_run_model(config_to_use)
        @info "Simulation completed successfully for scenario: $target_dir"
    catch e
        @error "An error occurred during the simulation:" exception=(e, catch_backtrace())
    end
end

# --- Script Execution ---
# Check if the user passed a directory argument from the command line.
# If not, default to the "examples/Mackerel" directory.
# Optional second argument selects an alternative configuration inside that
# directory, e.g. a habitat-change scenario:
#   julia run_scenario.jl examples/SEDAR/GulfOfMexico/RedSnapper files_no_closures.csv
target_directory = length(ARGS) > 0 ? ARGS[1] : "examples/Mackerel"
config_name = length(ARGS) > 1 ? ARGS[2] : "files.csv"

run_scenario(target_directory, config_name)