## Predation Components

The `predation.jl` file contains all the functions that govern how agents find, select, and consume prey. This is one of the most computationally intensive parts of the model and is divided into three distinct systems: a spatial index for fast searching, a detailed agent-on-agent predation model, and a background predation model for diffuse resources.

### 1. Spatial Indexing System

To make the process of finding nearby prey efficient, especially on the GPU, the model first builds a spatial index at the beginning of each timestep. This process sorts all agents based on their grid cell location.

#### `build_spatial_index!(model)`
This function orchestrates the creation of the spatial index. It first calls a GPU kernel (`assign_cell_ids_kernel!`) to assign a unique linear ID to each agent based on its `(pool_x, pool_y, pool_z)` coordinates. It then sorts the agents by cell ID and records, for each grid cell, the start and end positions of its agents in the sorted order. This creates a set of pointers (`cell_starts`, `cell_ends`) that allow kernels to perform very fast, localized searches by only looking at agents within a specific grid cell.

### 2. Agent-on-Agent Predation ("Record-and-Resolve")
This system models direct predation between focal species agents and their consumption of the resource grid. It uses a three-step process to handle the complex, parallel interactions efficiently and safely.

#### calculate_distances_prey!(...)
This is the launcher for the first step. It prepares all the necessary data (agent data, prey data, resource grids, trait parameters) and then calls the find_best_prey_kernel! to run on the GPU.

The find_best_prey_kernel! is where each predator "records" its intent to eat. Each predator searches the 3×3 neighborhood of cells around it, at its own depth layer, for agents of other species. It also searches its own cell's resource groups. Prey must be within the predator's visual range and its size window (`Min_Prey`–`Max_Prey` × predator length). The single most profitable target (prey energy divided by distance) is recorded in the predator's own slot, so no atomic operations are needed. With the optional `Diet` trait, only the named species and resource groups are considered. Leatherback turtles, for example, eat only gelatinous zooplankton, and sperm whales eat only cephalopods. The size window still applies.

####  resolve_consumption!(...)
This function is the second step and acts as a "referee." It runs on the CPU. It gathers the "intent to eat" records from all predators and resolves any conflicts that arise when multiple predators have targeted the same prey. It ensures that the biomass of a single prey is not over-consumed, allocating the available biomass among the competing predators. The result of this process is a successful_ration for each predator.

####  apply_consumption!(...)
This is the final step. The launcher function deconstructs all the necessary data and passes it to the apply_consumption_kernel!. This GPU kernel runs over all predators and "applies" the successful_ration that was determined by the referee. It updates the state of both the predator (increasing its ration and gut fullness) and the prey (decreasing its biomass and abundance).

### 3. Background Resource Predation
This system models the mortality imposed on focal species by diffuse, un-modeled predators (e.g., zooplankton). It is a three-kernel process designed for the GPU.

#### resource_predation!(model, output)
This is the main launcher function. It first calls calculate_prey_biomass_kernel! to sum the biomass of all focal species agents into a 3D grid. It then calls calculate_mortality_rate_kernel!, which uses this prey grid and the resource predator grid (model.resources.biomass) to calculate a mortality rate in each cell based on a Holling Type II functional response. Finally, it launches a kernel for each prey species (apply_resource_mortality_kernel!) to apply this calculated mortality rate to the individual agents.

### Updates

* **Structure refuge.** In the referee step, an attack on an agent succeeds with probability equal to the prey's `vulnerability` (1 − refuge × association; see [Benthic Habitat](benthic.md)). Diffuse resource predation on an agent is scaled by the same vulnerability.
* **Perception.** Foraging uses each agent's current depth and visual range, so DVM and dive transits can be productive (`Forage_In_Transit`).
* **Portability.** All kernels use backend-neutral atomics (`Atomix.jl`) and run on CPU or GPU.

Source: [`src/predation.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/predation.jl)
