## Behavioral Commands

`behavior.jl` decides what each agent does during a step.

### 1. Visual Range: `update_visual_range!(model, sp)`

A kernel computes each agent's prey-detection distance from its length, the size of the smallest acceptable prey, and light at its depth (surface irradiance attenuated with depth). Because it uses the agent's current depth, perception changes as animals migrate.

### 2. Behavior Dispatch: `behavior(model, sp, ind, outputs)`

| `Type` | Movement | Foraging |
|---|---|---|
| `non_mig` (also demersal or reef species) | Habitat-seeking horizontal movement | Every step |
| `dvm_strong` / `dvm_weak` | `dvm_action!`: daily migration between day and night depths (weak migrators ascend only when hungry) | Resting agents forage and move. Agents in transit forage if `Forage_In_Transit` = 1 |
| `pelagic_diver` | `dive_action!`: surface → descend → bottom phase → ascend | At the surface (and move), in the bottom phase, and in transit if `Forage_In_Transit` = 1 |

**Perception during migration and dives** (per species in `traits.csv`; all disabled for every species by `migration_perception = 0` in `params.csv`):

* `Forage_In_Transit` (default 1): migrating or diving agents search for prey within their visual range at their current depth, with `Transit_Forage_Frac` of the step's time. They make no horizontal habitat move that step.
* `Env_Limited_Migration`: migrations stop at the sea floor and at layers outside `Temp_Min`–`Temp_Max` or below `O2_Min`.
* `Prey_Tracking`: target depths move to the most prey-rich layer within ± `Prey_Tracking_Window_m`.

### 3. Decision and Foraging: `decision(model, sp, ind, outputs; allow_move, time_frac)`

Hungry agents (gut fullness below a random threshold) repeat a three-step foraging cycle up to `num_foraging_attempts` times while they have time and stomach space ([Predation](predation.md)):

1. find the best prey;
2. resolve competition for the same prey;
3. apply consumption.

The remaining time is then used for habitat-seeking movement (`movement_toward_habitat!`), unless `allow_move = false`. When currents are applied, pre-recruit larvae drift instead of seeking habitat.

Source: [`src/behavior.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/behavior.jl)
