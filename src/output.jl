# ===================================================================
# Data Structures and Functions for Model Output
# ===================================================================

"""
    generate_outputs(model::MarineModel)
This function creates the data structures for storing simulation results.
It is architecture-aware and will create arrays on the GPU if the model
is configured to run on a GPU.
"""
const DIET_OUTPUT = Ref{Bool}(true)

# (fishery, species) -> compact Fmort slot (0 = that fishery never catches it), and
# the fishery / species of each slot.
const FMORT_PAIRS = Ref(zeros(Int, 0, 0))
const FMORT_PAIR_FISHERY = Ref(Int[])
const FMORT_PAIR_SP = Ref(Int[])
function set_fmort_pairs!(model)
    nf, nsp = length(model.fishing), Int(model.n_species)
    P = zeros(Int, nf, nsp); pf = Int[]; ps = Int[]
    for (f, fishery) in enumerate(model.fishing), sp in 1:nsp
        name = model.individuals.animals[sp].p.SpeciesLong.second[sp]
        if name in fishery.target_species || name in fishery.bycatch_species
            push!(pf, f); push!(ps, sp); P[f, sp] = length(ps)
        end
    end
    FMORT_PAIRS[] = P; FMORT_PAIR_FISHERY[] = pf; FMORT_PAIR_SP[] = ps
    return nothing
end
const DIET_MODE = Ref{Symbol}(:spatial)

function generate_outputs(model::MarineModel, n_bins::Int32)
    arch = model.arch
    grid = model.depths.grid
    
    depthres = Int(grid[grid.Name .== "depthres", :Value][1])
    latres = Int(grid[grid.Name .== "latres", :Value][1])
    lonres = Int(grid[grid.Name .== "lonres", :Value][1])
    n_fish = length(model.fishing)
    n_total_species = model.n_species + model.n_resource

    # --- Create output arrays with the new PREDATOR size dimension ---
    # Dimensions are: [lon, lat, depth, pred_sp, prey_sp, pred_bin, prey_bin]
    
    # params.csv `diet_output`: `spatial` keeps the full array, lon x lat x depth x
    # species² x bins² (22 GB for the SEDAR Gulf grid); `total` sums it over space
    # (one cell: species² x bins², the domain-wide diet); `none` records nothing
    # (an empty array: every write is bounds-checked).
    dl = DIET_MODE[] == :spatial ? (lonres, latres, depthres) : DIET_MODE[] == :total ? (1, 1, 1) : (0, 0, 0)
    consumption = array_type(arch)(zeros(Float32, dl..., n_total_species, n_total_species, n_bins, n_bins))
    
    # Mortalities track predation ON agents.
    # NOTE: these accumulate *biomass* (Float32 grams) during a step; they are
    # converted to instantaneous rates at output time. They MUST be Float32 to
    # match the MarineOutputs struct and to avoid truncating fractional grams.
    Smort = array_type(arch)(zeros(Float32, lonres, latres, depthres, model.n_species, n_bins))

    # Predation mortality ON agents (biomass g) and "other" mortality (senescence
    # and any non-starvation/non-predation/non-fishing death). Same shape as Smort.
    Pmort = array_type(arch)(zeros(Float32, lonres, latres, depthres, model.n_species, n_bins))
    Omort = array_type(arch)(zeros(Float32, lonres, latres, depthres, model.n_species, n_bins))

    # Fishing mortality is ON agents FROM fisheries (biomass caught, Float32 g).
    # Stored compactly: one slot per (fishery, species) pair that can actually be
    # caught (targets and bycatch), [lon, lat, depth, pair, 1, bin], instead of
    # every fishery x every species. The output file still holds the full
    # [lon, lat, depth, fishery, species, bin] array (analysis.jl).
    set_fmort_pairs!(model)
    Fmort = array_type(arch)(zeros(Float32, lonres, latres, depthres, length(FMORT_PAIR_SP[]), 1, n_bins))
    
    abundance = array_type(arch)(zeros(Float32, lonres, latres, depthres, n_total_species,n_bins))
    biomass = array_type(arch)(zeros(Float32, lonres, latres, depthres, n_total_species,n_bins))
    # Standing biomass-by-size at the start of the current output interval; used as
    # the denominator when converting accumulated kill-biomass into instantaneous
    # rates, so F/S/P are deaths-over-interval / population-at-start-of-interval.
    biomass_ref = array_type(arch)(zeros(Float32, lonres, latres, depthres, n_total_species,n_bins))

    return MarineOutputs(Fmort, Smort, Pmort, Omort, consumption, abundance, biomass, biomass_ref)
end