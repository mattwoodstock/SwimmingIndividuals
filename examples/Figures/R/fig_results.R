# =============================================================================
# Regional results: one multi-panel figure per showcase region
# (examples/Showcase/<Region>), built from the model's standard outputs.
#   fig07_results_GulfOfMexico, fig08_results_SouthAtlantic, fig09_results_Caribbean
#
#   a  biomass trajectories (Population/MortalityTimeSeries_*.csv)
#   b  map of agent biomass at the last output (Individual/*.csv)
#   c  depth distribution, biomass weighted (Individual/*.csv)
#   d  length composition, abundance weighted (Individual/*.csv)
#   e  deaths by cause (MortalityBudget.csv)
#   f  diet composition (Population/*.h5, Diet)
#   g  catch, bycatch and dead discards by fleet (Fishery/*.csv, cumulative)
# =============================================================================

MORT_CAUSES <- c(pred_agents = "Predation (agents)", pred_resource = "Predation (resources)",
                 starvation = "Starvation", natural_M = "Residual natural M",
                 max_age = "Senescence", fishing = "Fishing")
COL_CAUSE <- c(`Predation (agents)` = "#0072B2", `Predation (resources)` = "#56B4E9",
               Starvation = "#E69F00", `Residual natural M` = "#999999",
               Senescence = "#CC79A7", Fishing = "#D55E00")

fig_region <- function(region, tag) {
  sc <- showcase(region)
  if (!sc$exists) { message("  no outputs for ", region, " (", sc$dir, "); skipped"); return(invisible()) }
  cols <- species_colours(sc)
  g <- region_grid(region)

  # ---- a: biomass trajectories -------------------------------------------------
  ts <- read_mortality_ts(sc)
  pa <- if (!is.null(ts)) {
    ts[, sp := factor(short_name(as.character(species)), levels = names(cols))]
    ts[, rel := biomass / biomass[which.min(iteration)], by = sp]
    lab <- ts[, .SD[which.max(iteration)], by = sp]
    ggplot(ts, aes(date, rel, colour = sp)) +
      geom_hline(yintercept = 1, linewidth = 0.25, colour = "grey60", linetype = 2) +
      geom_line(linewidth = 0.5) +
      geom_text(data = lab, aes(label = sp), hjust = -0.08, size = 1.9, show.legend = FALSE) +
      scale_colour_manual(values = cols, guide = "none") +
      scale_y_log10() +
      scale_x_date(date_labels = "%d %b", expand = expansion(mult = c(0.02, 0.42))) +
      labs(x = NULL, y = "Biomass relative to start") + theme_si()
  } else plot_spacer()

  ind <- read_individuals_ends(sc)
  last <- if (!is.null(ind)) ind[when == "last"] else NULL

  # ---- b: map of agent biomass --------------------------------------------------
  pb <- if (!is.null(last)) {
    m <- last[, .(B = sum(Biomass) / 1e6),   # tonnes
              by = .(lon = g$bbox[1] + (floor((X - g$bbox[1]) / g$cell) + 0.5) * g$cell,
                     lat = g$bbox[3] + (floor((Y - g$bbox[3]) / g$cell) + 0.5) * g$cell)]
    ggplot(m) + geom_tile(aes(lon, lat, fill = B), width = g$cell, height = g$cell) +
      geom_land(g$bbox) +
      scale_fill_viridis_c(option = "rocket", direction = -1, trans = "log10", name = "t per cell",
                           labels = scales::label_number(drop0trailing = TRUE)) +
      labs(x = NULL, y = NULL, title = format(max(last$date), "Agent biomass, %d %b %Y")) +
      theme_map() + theme(legend.key.height = unit(3, "mm"), legend.key.width = unit(2, "mm"))
  } else plot_spacer()

  # ---- c: depth distribution -------------------------------------------------------
  pc <- if (!is.null(last)) {
    ggplot(last, aes(species, Z, weight = Biomass, fill = species)) +
      geom_violin(scale = "width", linewidth = 0.2, colour = "grey30", alpha = 0.85, adjust = 1.5) +
      scale_fill_manual(values = cols, guide = "none") +
      scale_y_reverse() +
      labs(x = NULL, y = "Depth (m)") + theme_si() +
      theme(axis.text.x = element_text(angle = 35, hjust = 1))
  } else plot_spacer()

  # ---- d: length composition -------------------------------------------------------
  pd <- if (!is.null(ind)) {
    lc <- ind[Length > 0, .(N = sum(Abundance)),
              by = .(species, when, L = 10^(round(log10(Length) * 20) / 20))]
    lc[, p := N / sum(N), by = .(species, when)]
    ggplot(lc, aes(L, p, colour = species, linetype = when)) +
      geom_line(linewidth = 0.4) +
      scale_colour_manual(values = cols, guide = "none") +
      scale_linetype_manual(values = c(first = 3, last = 1), name = NULL,
                            labels = c(first = "start", last = "end")) +
      scale_x_log10(labels = scales::label_number()) +
      labs(x = "Length (mm)", y = "Proportion of numbers") + theme_si() +
      theme(legend.position = c(0.85, 0.9), legend.key.width = unit(4, "mm"))
  } else plot_spacer()

  # ---- e: deaths by cause --------------------------------------------------------
  mb <- read_mortality_budget(sc)
  pe <- if (!is.null(mb)) {
    mm <- melt(mb[stage != "larva"], id.vars = c("species", "stage", "date"),
               measure.vars = intersect(names(MORT_CAUSES), names(mb)), variable.name = "cause", value.name = "n")
    mm <- mm[, .(n = sum(n)), by = .(species, cause)]
    mm[, `:=`(sp = factor(short_name(as.character(species)), levels = rev(names(cols))),
              cause = factor(MORT_CAUSES[as.character(cause)], levels = MORT_CAUSES))]
    mm[, p := n / sum(n), by = sp]
    ggplot(mm[is.finite(p)], aes(p, sp, fill = cause)) +
      geom_col(width = 0.7) +
      scale_fill_manual(values = COL_CAUSE, name = NULL, drop = FALSE) +
      scale_x_continuous(labels = scales::label_percent(), expand = c(0, 0)) +
      labs(x = "Share of post-larval deaths", y = NULL) + theme_si() +
      theme(legend.key.size = unit(2.5, "mm"))
  } else plot_spacer()

  # ---- f: diet composition -------------------------------------------------------
  dt <- diet_totals(sc)
  pf <- if (!is.null(dt) && nrow(dt[is.finite(share)])) {
    dt <- dt[is.finite(share)]
    dt[, prey := fifelse(prey %in% sc$species, "Modelled agents", prey)]
    dt <- dt[, .(share = sum(share)), by = .(pred, prey)]
    keep <- dt[, .(m = max(share)), by = prey][m >= 0.05, prey]
    dt[!prey %in% keep, prey := "Other resources"]
    dt <- dt[, .(share = sum(share)), by = .(pred, prey)]
    lev <- c(setdiff(dt[, sum(share), by = prey][order(-V1), prey], c("Modelled agents", "Other resources")),
             "Other resources", "Modelled agents")
    lev <- lev[lev %in% dt$prey]
    dt[, prey := factor(prey, levels = lev)]
    dt[, pred := factor(pred, levels = rev(names(cols)))]
    prey_cols <- setNames(c(grDevices::hcl.colors(max(1, length(lev) - 2), "Teal")[seq_len(max(0, length(lev) - 2))],
                            "grey80", "#D55E00")[seq_along(lev)], lev)
    prey_cols[["Other resources"]] <- "grey80"
    if ("Modelled agents" %in% lev) prey_cols[["Modelled agents"]] <- "#D55E00"
    ggplot(dt, aes(share, pred, fill = prey)) +
      geom_col(width = 0.7) +
      scale_fill_manual(values = prey_cols, name = "Prey") +
      scale_x_continuous(labels = scales::label_percent(), expand = c(0, 0)) +
      labs(x = "Share of consumed biomass", y = NULL) + theme_si() +
      theme(legend.key.size = unit(2.5, "mm"))
  } else plot_spacer()

  # ---- g: fisheries ---------------------------------------------------------------
  fy <- read_fishery(sc)
  pg <- if (!is.null(fy)) {
    fy <- fy[ts == max(ts)]
    fm <- melt(fy, id.vars = "Name", measure.vars = c("Tonnage", "Bycatch_Tonnage", "DeadDiscard_Tonnage"),
               variable.name = "what", value.name = "t")
    fm[, what := factor(c(Tonnage = "Landings", Bycatch_Tonnage = "Bycatch",
                          DeadDiscard_Tonnage = "Dead discards")[as.character(what)],
                        levels = c("Landings", "Bycatch", "Dead discards"))]
    fm <- fm[t > 0]
    fm[, Name := gsub("_", " ", Name)]
    ord <- fm[, sum(t), by = Name][order(V1), Name]
    fm[, Name := factor(Name, levels = ord)]
    ggplot(fm, aes(t, Name, fill = what)) +
      geom_col(width = 0.7) +
      scale_fill_manual(values = c(Landings = "#0072B2", Bycatch = "#E69F00", `Dead discards` = "#D55E00"),
                        name = NULL) +
      scale_x_continuous(expand = expansion(mult = c(0, 0.05)), labels = scales::label_number(big.mark = ",")) +
      labs(x = sprintf("Tonnes in %d days", round(as.numeric(max(fy$date) - sc$start))), y = NULL) +
      theme_si() + theme(legend.key.size = unit(2.5, "mm"), axis.text.y = element_text(size = 5.5))
  } else plot_spacer()

  layout <- "
AABB
CCDD
EEFF
GGFF
"
  p <- (pa + pb + pc + pd + pe + pf + pg) +
    plot_layout(design = layout, heights = c(1, 1, 1, 1)) +
    plot_annotation(
      title = REGIONS[[region]], tag_levels = "a",
      caption = cite(sprintf("SwimmingIndividuals showcase run examples/Showcase/%s (%d days from %s, %g-h steps)",
                             region, round(as.numeric(sc$params$nts) * sc$dt / 1440), format(sc$start, "%d %b %Y"),
                             sc$dt / 60),
                     "forcing CEFI MOM6-COBALT NWA12 (Ross et al. 2023)",
                     "life history and fleets from SEDAR assessments and FishBase/SeaLifeBase (examples/SEDAR/SOURCES.md)",
                     "protected-species parameters from examples/ProtectedSpecies/SOURCES.md",
                     "size-based predation (Scheffer et al. 1995; Andersen 2019)")) &
    theme(plot.tag = element_text(face = "bold", size = 9), plot.title = element_text(face = "bold", size = 9)) &
    caption_theme
  save_fig(p, sprintf("fig%02d_results_%s", tag, region), "double", 190)
}

for (i in seq_along(REGIONS)) fig_region(names(REGIONS)[i], 6 + i)
