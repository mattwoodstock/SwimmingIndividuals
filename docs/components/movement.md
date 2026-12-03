## Movement Processes

`movement.jl` contains horizontal habitat-seeking, the vertical migration and dive kernels, and the redistribution of resources.

### 1. Habitat-Seeking Movement: `movement_toward_habitat!(model, sp, time)`

A multi-threaded host routine. For each agent with time left:

1. **Reach.** Swim speed × available time, capped by `Move_Max_km_day`.
2. **Goal.** A capacity-weighted choice among cells within reach (gradient following). Agents in unsuitable cells head to the nearest suitable habitat.
3. **Path.** A* search (`find_path`, cached), then travel along it as far as the distance budget allows (`reachable_point`).
4. **Site fidelity.** Agents with a stay flag ([Benthic Habitat](benthic.md)) do not move horizontally.
5. **Depth.** Agents stay above the sea floor. Demersal species (`Z_Reference = bottom`) are placed at a height above the local bottom drawn from their depth distribution.

### 2. Diel Vertical Migration: `dvm_action!(model, sp, weak)`

At dawn and dusk (06:00 and 18:00) new target depths are drawn by `draw_depth_targets`. The draws come from the day or night mixture distribution, are read as heights above the bottom for bottom-referenced species, are optionally steered to prey (`Prey_Tracking`), and are always kept above the sea floor. A kernel moves agents toward their targets at 4 m min⁻¹ (states: 0 surface, 2 descending, −1 at depth, 1 ascending). It stops at the sea floor and, with `Env_Limited_Migration`, at layers outside the temperature or O₂ limits.

### 3. Dives: `dive_action!(model, sp)`

A state machine with these states: 0 surface (recover for `Surface_Interval`) → 1 descend → 3 bottom phase (`Dive_Interval` minutes; foraging) → 2 ascend. A rested, hungry diver starts a new dive with a target drawn within its day or night dive range, optionally steered to prey and limited by the sea floor and environmental limits.

### 4. Resource Redistribution

* `move_resources!(model, month)`: at each new month, redistributes resource biomass and carrying capacity by habitat capacity (including benthic attraction) and depth profile. It then removes biomass from below the sea floor and applies the reef prey subsidy.
* `vertical_resource_movement!(model)`: switches resources between day and night depth profiles at dawn and dusk.

Source: [`src/movement.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/movement.jl)
