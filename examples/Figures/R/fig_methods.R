# =============================================================================
# Methods figure: model structure and the order of processes in one time step
# (src/timestep.jl), with the input files that drive each stage and the outputs.
#   fig03_schedule
# =============================================================================

fig_schedule <- function() {
  stages <- data.table(
    stage = c("Environment", "Environment", "Environment",
              "Movement", "Movement", "Movement",
              "Agents", "Agents", "Agents", "Agents", "Agents", "Agents",
              "Food web", "Food web", "Food web",
              "Output"),
    label = c("Ocean forcing update (T, O2, u, v; 3-D, monthly, linear in time)",
              "Benthic habitat, structures and time-varying closures",
              "Resource groups: monthly redistribution, diel vertical shift",
              "Habitat association and site fidelity",
              "Reynolds-weighted advection of eggs, larvae and agents",
              "Spatial index of agents (grid cell sort)",
              "Behaviour: DVM, dives, foraging (size window, Diet)",
              "Grazing on seagrass, algae and reef habitat",
              "Bioenergetics: C = R + SDA + F + U + growth + reproduction",
              "Reproduction and recruitment (season, thermal window, density)",
              "Fishing: selectivity, slot, bag, quota, release mortality",
              "Natural, starvation, senescence mortality; merging",
              "Resource predation on agents (Holling II, size based)",
              "Explicit mortality bookkeeping",
              "Resource growth (logistic, seasonal)",
              "Population grids, diets, mortality by cause, catch"),
    file = c("ocean_forcing.jl", "benthic.jl · fishery_zones.jl", "environment.jl",
             "benthic.jl", "advection.jl", "predation.jl",
             "behavior.jl · movement.jl", "grazing.jl", "energy.jl",
             "create.jl", "fisheries.jl", "mortality.jl · update.jl",
             "predation.jl", "mortality.jl", "update.jl",
             "analysis.jl · output.jl"))
  stages[, y := rev(seq_len(.N))]
  stages[, stage := factor(stage, levels = c("Environment", "Movement", "Agents", "Food web", "Output"))]
  bands_lab <- c(Environment = "Environment", Movement = "Movement", Agents = "Agents", `Food web` = "Food web", Output = "Out")
  col_stage <- c(Environment = "#56B4E9", Movement = "#009E73", Agents = "#E69F00",
                 `Food web` = "#0072B2", Output = "#999999")

  bands <- stages[, .(ymin = min(y) - 0.45, ymax = max(y) + 0.45), by = stage]
  inputs <- data.table(
    y = c(15.5, 13.5, 11, 8.5, 7, 5.5, 3),
    label = c("ocean_forcing.csv →\nCEFI MOM6 NetCDF", "benthic_raster, structures.csv,\nfishery_zones, closures",
              "grid.csv, bathymetry", "traits.csv, z distributions,\nenvi_pref, benthic_pref",
              "reproduction.csv,\nrecruitment_env.csv", "fishery.csv", "resource_traits.csv,\nz_pool, growth_seasonality"))
  outputs <- data.table(
    y = c(12, 9.5, 7, 4.5, 2),
    label = c("Individual/*.csv\n(agents: position, size, energy)", "Population/*.h5\n(biomass, abundance by size)",
              "MortalityBudget.csv\n(deaths by cause)", "Fishery/*.csv\n(catch, bycatch, discards)",
              "Diet matrix\n(predator × prey × size)"))

  p <- ggplot() +
    geom_rect(data = bands, aes(xmin = 0.92, xmax = 3.08, ymin = ymin, ymax = ymax, fill = stage), alpha = 0.12) +
    geom_text(data = bands, aes(x = 0.95, y = (ymin + ymax) / 2, label = bands_lab[as.character(stage)], colour = stage),
              angle = 90, fontface = "bold", size = 2.4, vjust = 1) +
    geom_label(data = stages, aes(x = 1.22, y = y, label = label, fill = stage), colour = "grey10", size = 2.05,
               label.size = 0, label.r = unit(0.6, "mm"), alpha = 0.35, label.padding = unit(0.9, "mm"),
               hjust = 0) +
    geom_text(data = stages, aes(x = 3.02, y = y, label = file), size = 1.7, colour = "grey40", hjust = 1,
              family = "mono") +
    geom_segment(data = stages[y > 1], aes(x = 1.12, xend = 1.12, y = y - 0.25, yend = y - 0.75),
                 arrow = arrow(length = unit(0.8, "mm")), linewidth = 0.25, colour = "grey50") +
    annotate("segment", x = 1.08, xend = 1.08, y = 1, yend = 16, linewidth = 0.25, colour = "grey50",
             arrow = arrow(length = unit(1, "mm"), ends = "last")) +
    annotate("text", x = 1.05, y = 16.4, label = "next time step (Δt = model_dt)", size = 2, hjust = 0, colour = "grey30") +
    geom_text(data = inputs, aes(x = 0.5, y = y, label = label), size = 1.85, lineheight = 0.9, colour = "grey15") +
    annotate("segment", x = 0.82, xend = 0.9, y = inputs$y, yend = inputs$y, linewidth = 0.25, colour = "grey50",
             arrow = arrow(length = unit(0.8, "mm"))) +
    geom_text(data = outputs, aes(x = 3.53, y = y, label = label), size = 1.9, lineheight = 0.9, colour = "grey15") +
    annotate("segment", x = 3.1, xend = 3.1, y = 1, yend = max(outputs$y), linewidth = 0.25, colour = "grey50") +
    annotate("segment", x = 3.1, xend = 3.2, y = outputs$y, yend = outputs$y, linewidth = 0.25, colour = "grey50",
             arrow = arrow(length = unit(0.8, "mm"))) +
    annotate("text", x = c(0.5, 2, 3.53), y = 17.3, label = c("Inputs", "One time step (src/timestep.jl)", "Outputs"),
             fontface = "bold", size = 2.6) +
    scale_fill_manual(values = col_stage, guide = "none") +
    scale_colour_manual(values = col_stage, guide = "none") +
    scale_x_continuous(limits = c(0.08, 3.95), expand = c(0, 0)) +
    scale_y_continuous(limits = c(0.4, 17.6), expand = c(0, 0)) +
    theme_void(base_size = 7) +
    labs(caption = cite("model described following the ODD protocol (Grimm et al. 2020)",
                        "super-individuals (Scheffer et al. 1995)",
                        "bioenergetics (Kitchell et al. 1977; Hanson et al. 1997)",
                        "forcing (Ross et al. 2023)")) +
    caption_theme
  save_fig(p, "fig03_schedule", "double", 125)
}

fig_schedule()
