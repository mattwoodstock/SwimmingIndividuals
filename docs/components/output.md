## Model Outputs & Analysis

These two files work together to handle all aspects of saving and processing the results of a simulation. The `output.jl` file is responsible for creating the data structures that hold the results, while the `analysis.jl` file contains the functions that process the raw model state into meaningful scientific outputs.

### 1. Output Data Structures (`output.jl`)

This file defines the `MarineOutputs` struct and the function that initializes it.

#### `generate_outputs(model)`
This function is called once at the beginning of a simulation to create all the large, multi-dimensional arrays needed to store the results. It is architecture-aware, meaning it will create standard `Array`s for a CPU simulation and `CuArray`s for a GPU simulation. This ensures that the output arrays reside on the same device as the agent data, which is crucial for performance. The function creates grids to store spatially explicit data on mortalities, fishing mortality, consumption, and abundance.

### 2. Analysis and Saving (analysis.jl)
This file contains the functions that perform the analysis at each output step, converting raw data (like the number of deaths) into standard scientific metrics (like instantaneous mortality rates) and saving the results to files.

#### GPU-Compliant Analysis Kernels
These are the high-performance GPU kernels that form the core of the analysis system.

#### mortality_rate_kernel!(...): This kernel runs in parallel over the 5D mortality grid. Each thread takes the number of deaths in a cell and the total abundance in that cell and calculates the instantaneous mortality rate (M or F).

#### init_abundances_kernel!(...): This kernel runs in parallel over all agents of a species. Each agent atomically adds its abundance to the correct cell in the 4D abundance grid, allowing for a highly efficient calculation of the spatial distribution of the population.

### Launcher Functions for Analysis
These functions are the high-level wrappers that prepare the data and launch the analysis kernels.

### Top-Level Output Functions
These are the main functions called from the TimeStep! loop to save the results.

#### timestep_results(sim): This function orchestrates the saving of all main outputs. It first gathers the data for all living individual agents from the GPU to the CPU and saves it as a CSV file. It then calls the analysis launcher functions (init_abundances!, instantaneous_mortality, fishing_mortality) to calculate the population-level metrics. Finally, it gathers these processed grids and saves them to an HDF5 file.

#### fishery_results(sim): This is a simpler, CPU-only function that loops through the fishery objects, gathers their summary statistics (e.g., cumulative catch), and saves them to a CSV file.

### Updates

* Individual CSVs add `Reynolds`, `StructureAssoc`, `Vulnerability`, `ResidenceDays` and `Mature` (0/1, used by calibration maturity targets).
* `Structures/structure_timeline.csv` records active features and mean cover by habitat type whenever the habitat changes.
* See [Running Simulations](../running_simulations.md#outputs) for the full list of outputs.

Source: [`src/output.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/output.jl), [`src/analysis.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/analysis.jl)
