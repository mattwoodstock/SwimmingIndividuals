## Fisheries

The `fisheries.jl` file contains all the functions related to the impact of human fishing activity on the simulated populations. This module is responsible for loading the complex regulations that define each fishery and for applying fishing mortality to the agents in a high-performance, parallel manner.

### 1. Loading Fishery Regulations

At the beginning of the simulation, the model needs to load and parse the rules for all the fisheries that will be active in the model world.

#### `load_fisheries(df)`
This function reads the `fisheries.csv` DataFrame, groups the data by the unique `FisheryName`, and constructs a `Fishery` object for each one. This object is a container for all the rules that govern that specific fishery, including its target and bycatch species, its annual quota, the start and end days of its season, the geographic area of its operation, and the gear selectivity parameters that determine which sizes of fish are most likely to be caught.

### 2. Applying Fishing Pressure
At each timestep, the model must determine which agents are caught by the active fisheries. This is a computationally intensive task that is handled by a high-performance GPU kernel.

#### fishing!(model, sp, day, outputs)
This is the main launcher function for the fishing submodel. It loops through each active fishery. For each one, it first performs a series of checks on the CPU to see if the fishery is open (i.e., within its season and under its quota). If it is, the function deconstructs the complex fishery object into a simple, GPU-compatible NamedTuple of parameters. It then calls the fishing_kernel! to run in parallel for all agents of the target species.

#### fishing_kernel!(...)
This GPU kernel is the core of the fishing model. Each thread handles a single agent. The kernel efficiently checks the agent against all the fishery's regulations: its location (in_area), its size (in_slot), and a probabilistic gear selectivity curve. If an agent passes all these filters, the kernel calculates the number of individuals caught from its school (incorporating a density-dependent effect) and uses robust atomic operations to safely subtract the removed biomass and abundance from the agent's state.

### Updates

* `SelectivityType` is optional (default `logistic`). `dome_shaped` uses `L50_2` and `Slope_2`.
* Biomass-linked quotas (`QuotaMode = rate`, `HarvestRate`, `QuotaMin`, `QuotaMax`, `Blim`, `Bthr`, `Bref`) are recomputed every January 1.
* The kernel uses backend-neutral atomics (`Atomix.jl`), so fishing runs on both CPU and GPU.

Source: [`src/fisheries.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/fisheries.jl)

### Zones, Closures, Release Mortality and Encounter Rate

* **Zones and closures** (`fishery_zones.jl`): each fishery has a fishable mask for the day, built from its active `closed` and `only` rules. The fishing kernel skips agents in cells where that fishery is closed. The mask is rebuilt only when the set of active rules changes (dates, months).
* **Release mortality:** fish encountered outside the retained size slot die with probability `DiscardMort_a + DiscardMort_b × depth`. They are counted in fishing mortality and in each fishery's `DeadDiscard_Tonnage` and `DeadDiscard_Individuals` outputs.
* **Encounter rate:** `Encounter` scales the chance that a school meets the gear each step. A fleet that keeps nothing (slot above the maximum size) with a low encounter rate represents closed-season discards.

Source: [`src/fishery_zones.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/fishery_zones.jl)
