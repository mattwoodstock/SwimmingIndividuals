## Energy Budget

The `energy.jl` file is the physiological engine of the model. It contains the `energy!` function, which is responsible for calculating the complete energy budget for every living agent at each timestep. This is where consumption is converted into growth and reproduction, and where the costs of living are paid.

### The "Gather, Compute, Update" Pattern

Because the bioenergetics calculations are complex and state-dependent, they are performed on the CPU using multi-threading for speed. To make this compatible with a GPU-based simulation, the `energy!` function uses a robust "Gather, Compute, Update" pattern:

1.  **Gather:** All necessary agent data is copied from the GPU to CPU memory at the beginning of the function.
2.  **Compute:** The main `for` loop iterates over all agents on the CPU, performing the detailed bioenergetics calculations.
3.  **Update:** The final, updated agent data is copied back from the CPU to the GPU in a single, efficient batch operation.

### Overview of `energy!`

For each living agent, the function performs the following key tasks:

1.  **Calculate Respiration:** It calculates the total respiratory cost (`R`) based on the agent's weight, temperature, and activity level. The model is flexible and can use different respiration models based on the species' `MR_type` (e.g., for standard fish, cetaceans, or deep-sea organisms).
2.  **Balance Energy Budget:** It calculates the net energy gain or loss for the timestep based on the "Wisconsin" bioenergetics model (`Consumption = Respiration + Waste + Growth + Reproduction`).
3.  **Allocate Surplus Energy:** Any surplus energy is first allocated to somatic growth, increasing the agent's biomass. Any remaining excess is then allocated to reproductive energy, but only if the agent is mature and in its designated spawning season.
4.  **Apply Starvation:** If an agent's energy balance is negative, it is subject to starvation mortality, and its `alive` status is set to `0.0`.
5.  **Trigger Reproduction:** After the main loop, it calls the `process_reproduction!` function (from `create.jl`) to handle the creation of new offspring from parents that have accumulated reproductive energy.

```julia
function energy!(model::MarineModel, sp::Int, temp::AbstractArray, indices)
    arch = model.arch
    p_cpu = model.individuals.animals[sp].p
    dt = model.dt

    # --- 1. GATHER DATA FROM DEVICE (GPU) TO HOST (CPU) ---
    # Reconstruct the StructArray on the CPU by copying each column individually.
    agent_data_device = model.individuals.animals[sp].data
    data_cpu = StructArray(
        x = Array(agent_data_device.x), y = Array(agent_data_device.y), z = Array(agent_data_device.z),
        length = Array(agent_data_device.length), abundance = Array(agent_data_device.abundance),
        biomass_ind = Array(agent_data_device.biomass_ind), biomass_school = Array(agent_data_device.biomass_school),
        energy = Array(agent_data_device.energy), gut_fullness = Array(agent_data_device.gut_fullness),
        cost = Array(agent_data_device.cost), pool_x = Array(agent_data_device.pool_x),
        pool_y = Array(agent_data_device.pool_y), pool_z = Array(agent_data_device.pool_z),
        active = Array(agent_data_device.active), ration = Array(agent_data_device.ration),
        alive = Array(agent_data_device.alive), vis_prey = Array(agent_data_device.vis_prey),
        mature = Array(agent_data_device.mature), age = Array(agent_data_device.age),
        cell_id = Array(agent_data_device.cell_id), sorted_id = Array(agent_data_device.sorted_id),
        repro_energy = Array(agent_data_device.repro_energy),
        best_prey_dist = Array(agent_data_device.best_prey_dist),
        best_prey_idx = Array(agent_data_device.best_prey_idx),
        best_prey_sp = Array(agent_data_device.best_prey_sp),
        best_prey_type = Array(agent_data_device.best_prey_type),
        successful_ration = Array(agent_data_device.successful_ration),
        temp_idx = Array(agent_data_device.temp_idx),
        cell_starts = Array(agent_data_device.cell_starts),
        cell_ends = Array(agent_data_device.cell_ends),
        mig_status = Array(agent_data_device.mig_status),
        target_z = Array(agent_data_device.target_z),
        interval = Array(agent_data_device.interval),
        dives_remaining = Array(agent_data_device.dives_remaining),
    )
    temp_cpu = Array(temp)

    # --- 2. COMPUTE BIOENERGETICS ON CPU ---
    # Get seasonal reproduction value
    spawn_season = CSV.read(model.files[model.files.File .== "reproduction", :Destination][1], DataFrame)
    species_name = p_cpu.SpeciesLong.second[sp]
    row_idx = findfirst(==(species_name), spawn_season.Species)
    spawn_val = row_idx !== nothing ? spawn_season[row_idx, model.environment.ts + 1] : 0.0
    
    spinup_check = model.iteration > model.spinup

    # Use CPU multi-threading for the main calculation loop
    @Threads.threads for ind in 1:length(data_cpu.x)
        if data_cpu.alive[ind] == 1.0
            # --- Gather Agent Properties (from CPU copies) ---
            my_temp = temp_cpu[ind]
            my_consumed = data_cpu.ration[ind]
            my_weight = data_cpu.biomass_school[ind]
            my_active_time = min(1.0, data_cpu.active[ind] / dt)
            my_z = data_cpu.z[ind]
            my_length = data_cpu.length[ind]
            my_energy = data_cpu.energy[ind]
            my_mature = data_cpu.mature[ind]

            # Get Species-Specific Trait Codes
            energy_ed = p_cpu.Energy_density.second[sp]
            taxa_code = p_cpu.Taxa.second[sp]
            energy_type_code = p_cpu.MR_type.second[sp]
            max_size = p_cpu.Max_Size.second[sp]

            # --- Respiration (R) ---
            R = 0.0
            if energy_type_code == 2 # "cetacean"
                min_fmr = (350.0 * (my_weight / 1000.0)^0.75) * (dt / 1440.0) / 4184.0
                max_fmr = (420.0 * (my_weight / 1000.0)^0.75) * (dt / 1440.0) / 4184.0
                R = min_fmr + (max_fmr - min_fmr) * my_active_time
            elseif energy_type_code == 3 # "deepsea"
                oxy = 13.6
                depth = max(1.0, my_z)
                if my_weight > 0; log_weight = log(my_weight); else continue; end
                inv_temp = 1000.0 / (273.15 + my_temp)
                log_depth = log(depth)
                lnr = (taxa_code == 1 ? 19.491 + 0.885 * log_weight - 5.770 * inv_temp - 0.261 * log_depth :
                       taxa_code == 2 ? 28.326 + 0.779 * log_weight - 7.903 * inv_temp - 0.365 * log_depth :
                       18.775 + 0.766 * log_weight - 5.265 * inv_temp - 0.113 * log_depth)
                R = (exp(lnr) / 1140.0 * (oxy * 1000.0)) / 60.0 * dt
            else # Default
                R0 = 0.02; k = 8.617e-5; TK = my_temp + 273.15
                rmr = R0 * my_weight^0.75 * exp(-0.65 / (k * TK))
                R = ((rmr / 2.0) * (1.0 - my_active_time)) + (rmr * my_active_time)
            end

            # --- Net Energy and Gut Evacuation ---
            sda_coeff, egestion_coeff, excretion_coeff = 0.05, 0.1, 0.05
            total_waste_and_cost = R + (my_consumed * (sda_coeff + egestion_coeff + excretion_coeff))
            net_energy = my_consumed - total_waste_and_cost
            
            if ismissing(total_waste_and_cost)
                continue
            end
            data_cpu.cost[ind] = total_waste_and_cost

            my_energy += net_energy

            evac_prop = min(1.0, 0.053 * exp(0.073 * my_temp))
            if evac_prop < 1.0
                data_cpu.gut_fullness[ind] *= exp((dt / 60.0) * log(1.0 - evac_prop))
            else
                data_cpu.gut_fullness[ind] = 0.0
            end

            # --- Growth & Reproduction ---
            r_max = my_weight * energy_ed * 0.2
            excess = max(0.0, my_energy - r_max)
            my_energy = min(r_max, my_energy)

            if my_length < max_size && excess > 0.0
                growth_prop = exp(-5.0 * my_length / max_size)
                growth_energy = excess * growth_prop
                new_biomass = data_cpu.biomass_school[ind] + (growth_energy / energy_ed)
                data_cpu.biomass_school[ind] = new_biomass
                my_energy -= growth_energy
                excess -= growth_energy
            end

            if my_mature == 1.0 && excess > 0.0 && spawn_val > 0.0
                data_cpu.repro_energy[ind] = excess
                my_energy -= excess
            end

            data_cpu.energy[ind] = my_energy
            
            # --- Starvation ---
            if my_energy < 0.0 && spinup_check
                data_cpu.alive[ind] = 0.0
            end
        end
    end
    
    # --- Process Reproduction on the CPU ---
    repro_inds = findall(data_cpu.repro_energy .> 0)
    if !isempty(repro_inds)
        parent_data_for_repro = (
            x = data_cpu.x[repro_inds], y = data_cpu.y[repro_inds], z = data_cpu.z[repro_inds],
            pool_x = data_cpu.pool_x[repro_inds], pool_y = data_cpu.pool_y[repro_inds], pool_z = data_cpu.pool_z[repro_inds],
            biomass_ind = data_cpu.biomass_ind[repro_inds]
        )
        new_offspring = calculate_new_offspring_cpu(p_cpu, parent_data_for_repro, data_cpu.repro_energy[repro_inds], spawn_val,sp)
        
        if new_offspring !== nothing
            num_new = length(new_offspring.x)
            if num_new > 0
                dead_slots = findall(data_cpu.alive .== 0)
                num_to_add = min(num_new, length(dead_slots))
                if num_to_add > 0
                    slots_to_fill = @view dead_slots[1:num_to_add]
                    for (field, values) in pairs(new_offspring)
                        getproperty(data_cpu, field)[slots_to_fill] .= @view(values[1:num_to_add])
                    end
                    data_cpu.alive[slots_to_fill] .= 1.0
                end
            end
            data_cpu.repro_energy[repro_inds] .= 0.0
        end
    end

    # --- 3. UPDATE: Copy the modified CPU data back to the original device array ---
    copyto!(model.individuals.animals[sp].data, data_cpu)

    return nothing
end

### Taxon-specific bioenergetics

The `MR_type` trait selects a set of bioenergetic defaults (`taxon_energetics` in `energy.jl`). Each value can be overridden by an optional trait of the same name.

| MR_type | Taxon | Respiration | SDA | Egestion | Excretion | Other defaults |
|---|---|---|---|---|---|---|
| 1 | fish (default) | `Resp_a · W^Resp_b · exp(Resp_q · T)` mg O₂ day⁻¹ (with `Resp_b` < 0, `Resp_a · W^Resp_b` is per gram) | 0.15 | 0.20 | 0.08 | |
| 2 | marine mammal | field metabolic rate `FMR_coef · kg^0.75` kcal day⁻¹ (×1.2 when active), independent of water temperature | 0.12 | 0.10 | 0.05 | `FMR_coef` 350; `Repro_Mode` birth |
| 3 | deep-sea | depth- and temperature-dependent (Drazen) | 0.15 | 0.20 | 0.08 | |
| 4 | crustacean (decapod) | allometric, as fish | 0.12 | 0.15 | 0.07 | `Molt_Increment` 0.08, `Molt_Cost` 0.10 |
| 5 | mollusc (gastropod) | allometric, as fish | 0.10 | 0.35 | 0.08 | `Determinate_Growth` 1 |
| 6 | reptile (sea turtle) | allometric, as fish | 0.10 | 0.25 | 0.05 | `Repro_Mode` birth |

**Molting (crustaceans).** Energy still accrues to body mass every step, but length only changes at a molt: when the length that the agent's mass supports reaches `(1 + Molt_Increment)` times its current length, length jumps by that increment and the agent pays `Molt_Cost` of its body energy (the exuvia and the post-molt soft-shell period). With `Molt_Increment = 0` growth is continuous.

**Determinate growth (molluscs).** Queen conch and other gastropods stop growing in length when mature (the conch lip). With `Determinate_Growth = 1`, mature agents put all surplus energy into reproduction.

**Offspring cost.** With `Repro_Mode = broadcast` the energy of one offspring is that of a pelagic egg. With `birth` it is at least the energy of an animal of `Larval_Size` (`LWR_a · (Larval_Size/10)^LWR_b · Energy_density`), so a dolphin calf or a turtle clutch costs what it should, and fecundity follows from the energy a mother has stored.

**Parameter sources** (as used in the examples):

- Spiny lobster (`MR_type` 4): `Resp_a` 0.202, `Resp_b` 0.814, `Resp_q` 0.117, from Crear & Forteath (2000), *Panulirus cygnus*: log₁₀ MO₂ = 0.814 log₁₀ W + 0.051 T − 2.075 (mg O₂ h⁻¹), i.e. `Resp_a` = 24 · 10^−2.075 mg O₂ day⁻¹. This agrees with 22–29 mg O₂ kg⁻¹ h⁻¹ measured for *P. interruptus* (Díaz-Iglesias et al. 2004).
- Queen conch (`MR_type` 5): `Resp_a` 0.223, `Resp_b` 0.75, `Resp_q` 0.0693. These are generic gastropod values; we found no adult measurement.
- Sea turtles (`MR_type` 6): `Resp_a` 0.394, `Resp_b` 0.83, `Resp_q` 0.0916. That is a resting rate of 0.3 ml O₂ kg⁻¹ min⁻¹ for a 50 kg turtle at 25 °C, with a mass exponent of 0.83 (green turtle) and a Q₁₀ of 2.5.
  - Leatherbacks keep warm bodies (gigantothermy). They use twice the rate with a weak temperature response (`Resp_q` 0.04).
- Marine mammals (`MR_type` 2): `FMR_coef` is about 3× Kleiber (200) for bottlenose dolphins and 2× (140) for large whales.
  - Manatees have a low metabolic rate, about 25–35 % of Kleiber (`FMR_coef` 60).

### Grazing

Herbivores feed on bottom habitat rather than on resource groups (`grazing.jl`). Examples are green turtles, manatees, queen conch and parrotfish.

A species grazes when its `Graze_Habitat` trait names benthic habitat types. Each step, an agent within `Graze_Band_m` of the sea floor adds the following to its ration:

`Graze_Ration · C / (C + Graze_Half) · W · N · dt/1 day`

Here `C` is the summed cover of those habitat types in its cell. The intake carries `Graze_ED` J g⁻¹. It is assimilated with the species' `Egestion`, `SDA` and `Excretion`, so low-digestibility forage (seagrass, about 50 % egested) is set through `Egestion`. Forage is not depleted.

### Updates

* All agent fields are copied generically between device and host, so fields added to agents flow through energetics and reproduction unchanged.
* `Max_Age` is optional (default 25 years) and acts as a terminal age.
* Reproduction uses `recruitment_env.csv`: a thermal window for egg and larval survival, local density dependence and lognormal recruitment variability. New recruits start with no structure association and full predation vulnerability.
* Temperature comes from `individual_temp!`, which is depth-resolved with 3D forcing.

Source: [`src/energy.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/energy.jl)
