"""
    SwimmingIndividuals

A high-performance agent-based model (ABM) for simulating individual-based marine 
ecosystem dynamics. This module encapsulates life histories, behaviors, 
bioenergetics, predation, and fishing impacts within a modular, 
architecture-aware framework.
"""
module SwimmingIndividuals

# --- 1. EXTERNAL DEPENDENCIES ---
# All dependencies listed in Project.toml must be loaded here.
using PlanktonIndividuals
using Distributions
using Random
using CSV
using DataFrames
using StructArrays
using Statistics
using Dates
using Optim
using LinearAlgebra
using Tables
using CUDA
using LoopVectorization
using NCDatasets
using StaticArrays
using Interpolations
using DelimitedFiles
using StatsBase
using Plots
using NearestNeighbors
using QuadGK
using Printf
using HDF5
using Serialization
using Downloads
using CodecZlib
using SHA
using Tar
using JSON
using Base64

# Specific sub-components and hardware abstraction tools
using PlanktonIndividuals.Grids
using PlanktonIndividuals.Architectures: device, Architecture, GPU, CPU, rng_type, array_type
using KernelAbstractions
using KernelAbstractions: @kernel, @index
# Backend-neutral atomics: Atomix.@atomic lowers to native CUDA atomics on the GPU
# (via Atomix's CUDA extension) and to pointer atomics on the CPU. CUDA.@atomic only
# works on device arrays, so the shared kernels failed on the CPU backend.
using Atomix: @atomic

# --- 2. SOURCE FILE INCLUSIONS ---
# The order of inclusion is critical to ensure types and utilities are 
# defined before they are used by high-level logic.
include("utilities.jl")   # General helper functions and math
include("asc_environment.jl") # Model-native XML / ESRI .asc time-varying forcing (defines ENV_FORCING)
include("create.jl")      # Agent and Resource construction/initialization
include("environment.jl") # NetCDF loading and habitat suitability
include("ocean_forcing.jl") # 3D date-indexed NetCDF forcing (T/S/O2/currents) + regridding
include("ocean_fetch.jl")   # Automated subsetting from CEFI MOM6 / HYCOM / GLORYS / OPeNDAP
include("benthic.jl")       # Time-varying benthic structure, refuge, fidelity, prey boost
include("seabed.jl")        # dbSEABED gravel/sand/mud/rock habitat rasters (GeoTIFF reader)
include("advection.jl")     # Reynolds-number-weighted advection by currents
include("simulation.jl")  # Simulation and Model structs
include("output.jl")      # Data structures for simulation results
include("behavior.jl")    # Perception and decision-making logic
include("movement.jl")    # Pathfinding and vertical migration
include("predation.jl")   # Foraging and consumption resolution
include("mortality.jl")   # Survival and dead agent management
include("fishery_zones.jl") # Zone masks and time-varying spatial closures
include("fisheries.jl")   # Fleet dynamics and harvest logic
include("energy.jl")      # Metabolic costs and growth partitioning
include("grazing.jl")     # Grazing on benthic primary producers (seagrass, algae)
include("spinup.jl")        # Spin-up biomass rescaling / nudging
include("diagnostics.jl")    # Optional mortality budget by cause
include("timestep.jl")    # Timestep orchestration
include("analysis.jl")    # Post-processing and data export
include("update.jl")      # State updates and maintenance
include("data_manager.jl")  # On-demand example data (download bundle / build from source)
include("model.jl")       # High-level entry point (setup_and_run_model)
include("calibration/Calibration.jl") # ABC-SMC calibration to field data (submodule)
using .Calibration: calibrate, evaluate_parameters

# --- 3. PUBLIC API EXPORTS ---
# These functions and types are available to the user upon `using SwimmingIndividuals`
export 
    # Core Objects
    MarineModel, 
    MarineSimulation, 
    MarineOutputs,

    # Primary Entry Point
    setup_and_run_model,
    fetch_example_data,

    # Calibration to field data (ABC-SMC + GP emulator)
    Calibration,
    calibrate,
    evaluate_parameters,

    # Component Launchers
    runSI,
    generate_environment!,
    generate_individuals,
    initialize_resources,
    load_fisheries,

    # Checkpoint / Restart
    save_checkpoint,
    load_checkpoint!,

    # Time-varying ASC environmental forcing
    load_env_forcing,
    update_environment_from_asc!,
    parse_env_config,

    # 3D ocean forcing, data download, structure and advection
    load_ocean_forcing,
    update_ocean_forcing!,
    fetch_ocean_data,
    import_boem_platforms,
    fetch_dbseabed,
    read_geotiff,
    load_benthic,
    update_benthic!,
    advect!,
    seawater_kinematic_viscosity

end # module SwimmingIndividuals