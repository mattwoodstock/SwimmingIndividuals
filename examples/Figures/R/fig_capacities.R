# =============================================================================
# Model capacities across the three showcase regions (one synthesis figure).
#   fig10_capacities
#
#   a  emergent food webs: trophic level from the simulated diet matrix
#   b  emergent length-at-age against the von Bertalanffy input, one species per taxon
#   c  Reynolds number of every agent: passive drift of early stages
#   d  protected species: human-caused versus natural deaths (annualised)
#   e  habitat selection: biomass share on each habitat relative to its area share
# =============================================================================

TAXON_OF <- function(tr) {
  mr <- suppressWarnings(as.numeric(tr$MR_type)); mr[is.na(mr)] <- 1
  factor(c(`1` = "Fish", `2` = "Marine mammal", `3` = "Fish", `4` = "Crustacean", `5` = "Mollusc",
           `6` = "Sea turtle")[as.character(mr)], levels = names(COL_TAXON))
}
all_showcases <- Filter(function(sc) sc$exists, lapply(names(REGIONS), showcase))

#' Trophic level of each agent species from the diet shares (resources: 1 for
#' plants and detritus, 2 otherwise), solved by fixed-point iteration.
trophic_web <- function(sc) {
  dt <- diet_totals(sc)
  if (is.null(dt)) return(NULL)
  dt <- dt[is.finite(share) & share > 0]
  res_tl <- ifelse(grepl("grass|alga|phyto|detrit|plant|macrophyte", sc$resources, ignore.case = TRUE), 1, 2)
  tl <- c(setNames(rep(3, length(sc$species)), short_name(sc$species)), setNames(res_tl, sc$resources))
  dt[, prey := ifelse(prey %in% sc$species, short_name(prey), prey)]
  for (k in 1:50) {
    new <- dt[, .(tl = 1 + sum(share * tl[prey])), by = pred]
    tl[new$pred] <- new$tl
  }
  nodes <- data.table(node = names(tl), tl = tl,
                      kind = ifelse(names(tl) %in% short_name(sc$species), "Agent", "Resource"))
  used <- unique(c(dt[share >= 0.02, prey], dt$pred))
  nodes <- nodes[node %in% used]
  nodes[, x := frank(paste(sprintf("%05.2f", tl), node))]
  nodes[, x := (x - 1) / max(1, .N - 1)]
  e <- dt[share >= 0.02][nodes, on = .(prey = node), nomatch = 0][, .(pred, prey, share, x0 = x, y0 = tl)]
  e <- e[nodes, on = .(pred = node), nomatch = 0][, .(pred, prey, share, x0, y0, x1 = x, y1 = tl)]
  tr <- sc$traits
  nodes[, taxon := TAXON_OF(tr)[match(node, short_name(tr$SpeciesLong))]]
  list(nodes = nodes[, region := REGIONS[[sc$region]]], edges = e[, region := REGIONS[[sc$region]]])
}

fig_capacities <- function() {
  if (!length(all_showcases)) { message("  no showcase outputs; fig10 skipped"); return(invisible()) }

  # ---- a: food webs ----------------------------------------------------------------
  webs <- Filter(Negate(is.null), lapply(all_showcases, trophic_web))
  pa <- if (length(webs)) {
    N <- rbindlist(lapply(webs, `[[`, "nodes"), fill = TRUE); E <- rbindlist(lapply(webs, `[[`, "edges"))
    N[, fillc := fifelse(kind == "Resource", "Resource", as.character(taxon))]
    ggplot() +
      geom_curve(data = E, aes(x0, y0, xend = x1, yend = y1, linewidth = share, alpha = share),
                 curvature = 0.15, colour = "grey35") +
      geom_point(data = N, aes(x, tl, fill = fillc, shape = kind), size = 2.2, stroke = 0.25) +
      geom_text(data = N, aes(x, tl, label = node), size = 1.55, vjust = -1.1, lineheight = 0.85) +
      facet_wrap(~ region, nrow = 1) +
      scale_linewidth(range = c(0.1, 1.1), guide = "none") +
      scale_alpha(range = c(0.25, 0.8), guide = "none") +
      scale_shape_manual(values = c(Agent = 21, Resource = 22), guide = "none") +
      scale_fill_manual(values = c(COL_TAXON, Resource = "grey85"), name = NULL) +
      scale_x_continuous(expand = expansion(mult = 0.08)) +
      scale_y_continuous(expand = expansion(mult = c(0.05, 0.12))) +
      labs(x = NULL, y = "Trophic level") + theme_si() +
      theme(axis.text.x = element_blank(), axis.ticks.x = element_blank(), axis.line.x = element_blank(),
            legend.position = "bottom", legend.key.size = unit(2.5, "mm"))
  } else plot_spacer()

  # Individual snapshots (last output) from all regions
  ind <- rbindlist(lapply(all_showcases, function(sc) {
    d <- read_individuals_ends(sc); if (is.null(d)) return(NULL)
    tx <- TAXON_OF(sc$traits)
    d[when == "last"][, `:=`(region = REGIONS[[sc$region]], taxon = tx[Species])]
  }), fill = TRUE)

  # ---- b: emergent length-at-age ------------------------------------------------------
  pb <- if (nrow(ind)) {
    tr <- rbindlist(lapply(all_showcases, function(sc) {
      t <- sc$traits; data.table(region = REGIONS[[sc$region]], species = short_name(t$SpeciesLong),
                                 taxon = TAXON_OF(t), Linf = as.numeric(t$Linf), K = as.numeric(t$K),
                                 t0 = as.numeric(t$t0))
    }))
    # one well-sampled species per taxon
    pick <- ind[, .(n = .N), by = .(taxon, region, species = as.character(species))][order(-n)][, .SD[1], by = taxon]
    pts <- ind[pick, on = .(taxon, region, species)]
    if (nrow(pts) > 20000) pts <- pts[sample(.N, 20000)]
    vb <- tr[pick, on = .(taxon, region, species)][is.finite(Linf) & is.finite(K)]
    curves <- vb[, .(age = seq(0, max(1, pts[species == .BY$species, max(Age) / 365]) * 1.05, length.out = 120)),
                 by = .(species, taxon, Linf, K, t0)]
    curves[, L := pmax(0, Linf * (1 - exp(-K * (age - fifelse(is.finite(t0), t0, 0)))))]
    pts[, lab := paste0(species, " (", taxon, ")")]; curves[, lab := paste0(species, " (", taxon, ")")]
    ggplot(pts, aes(Age / 365, Length)) +
      geom_point(aes(colour = taxon), size = 0.25, alpha = 0.25, shape = 16) +
      geom_line(data = curves, aes(age, L), colour = "black", linewidth = 0.4, linetype = 2) +
      facet_wrap(~ lab, scales = "free", nrow = 1, labeller = label_wrap_gen(22)) +
      scale_colour_manual(values = COL_TAXON, guide = "none") +
      labs(x = "Age (years)", y = "Length (mm)") + theme_si() +
      theme(strip.text = element_text(size = 5.8))
  } else plot_spacer()

  # ---- c: Reynolds number and passive drift -------------------------------------------
  pc <- if (nrow(ind) && "Reynolds" %in% names(ind)) {
    r <- ind[Reynolds > 0 & Length > 0]
    if (nrow(r) > 30000) r <- r[sample(.N, 30000)]
    ggplot(r, aes(Length, Reynolds, colour = taxon)) +
      annotate("rect", xmin = 0, xmax = Inf, ymin = 0, ymax = 300, fill = "#56B4E9", alpha = 0.12) +
      geom_point(size = 0.3, alpha = 0.3, shape = 16) +
      geom_hline(yintercept = 300, linewidth = 0.3, linetype = 2) +
      annotate("text", x = min(r$Length), y = 300, label = "Re50 = 300: half passive", hjust = 0, vjust = -0.5,
               size = 1.9) +
      scale_x_log10(labels = scales::label_number(drop0trailing = TRUE)) +
      scale_y_log10(labels = scales::label_number(big.mark = ",", drop0trailing = TRUE)) +
      scale_colour_manual(values = COL_TAXON, name = NULL, drop = TRUE) +
      guides(colour = guide_legend(override.aes = list(size = 1.5, alpha = 1))) +
      labs(x = "Length (mm)", y = "Reynolds number") + theme_si() +
      theme(legend.position = c(0.25, 0.85), legend.key.size = unit(2.5, "mm"))
  } else plot_spacer()

  # ---- d: protected species, human-caused vs natural deaths -----------------------------
  pd <- {
    d <- rbindlist(lapply(all_showcases, function(sc) {
      mb <- read_mortality_budget(sc); if (is.null(mb)) return(NULL)
      tx <- TAXON_OF(sc$traits); prot <- sc$species[tx %in% c("Sea turtle", "Marine mammal")]
      mb <- mb[species %in% prot & stage == "postlarval"]
      if (!nrow(mb)) return(NULL)
      days <- as.numeric(diff(range(mb$date))) + as.numeric(sc$params$mortality_budget)
      mb[, .(N = mean(abundance), Fishing = sum(fishing),
             Natural = sum(natural_M + pred_agents + pred_resource + starvation + max_age)),
         by = species][, `:=`(region = REGIONS[[sc$region]], days = days)]
    }))
    if (nrow(d)) {
      d <- melt(d, id.vars = c("species", "region", "N", "days"), variable.name = "cause", value.name = "deaths")
      d[, rate := deaths / N * 365 / days]
      d[, lab := paste0(short_name(as.character(species)), "\n", sub("US ", "", region))]
      ggplot(d, aes(rate, lab, fill = cause)) +
        geom_col(position = position_dodge(width = 0.75), width = 0.7) +
        scale_fill_manual(values = c(Fishing = "#D55E00", Natural = "#999999"),
                          labels = c(Fishing = "Fisheries interactions", Natural = "Natural causes"), name = NULL) +
        scale_x_continuous(labels = scales::label_percent(), expand = expansion(mult = c(0, 0.05))) +
        labs(x = "Annualised deaths (share of stock)", y = NULL) + theme_si() +
        theme(legend.position = "bottom", legend.key.size = unit(2.5, "mm"), axis.text.y = element_text(size = 5.5))
    } else plot_spacer()
  }

  # ---- e: habitat selection ----------------------------------------------------------
  pe <- if (nrow(ind)) {
    sel <- rbindlist(lapply(all_showcases, function(sc) {
      h <- region_habitat(sc$region); if (is.null(h) || !nrow(h)) return(NULL)
      g <- region_grid(sc$region); hk <- h[, .(i = round((lon - g$bbox[1]) / g$cell - 0.5),
                                               j = round((lat - g$bbox[3]) / g$cell - 0.5), hab = variable)]
      a <- ind[region == REGIONS[[sc$region]]]
      a[, `:=`(i = floor((X - g$bbox[1]) / g$cell), j = floor((Y - g$bbox[3]) / g$cell))]
      a <- hk[a, on = .(i, j), nomatch = 0]
      use <- a[, .(B = sum(Biomass)), by = .(species, hab)][, use := B / sum(B), by = species]
      avail <- hk[, .(avail = .N / nrow(hk)), by = hab]
      use <- avail[use, on = "hab"][, `:=`(region = REGIONS[[sc$region]], ivlev = log2(use / avail))]
      use[, lab := paste0(as.character(species), " · ", sub("US |Gulf of ", "", region))]
      use
    }))
    if (nrow(sel)) {
      sel[, hab := factor(HAB_LABEL[as.character(hab)], levels = HAB_LABEL)]
      sel[, ivlev := pmax(-4, pmin(4, ivlev))]
      ggplot(sel, aes(hab, lab, fill = ivlev)) +
        geom_tile(colour = "white", linewidth = 0.2) +
        scale_fill_gradient2(low = "#2166AC", mid = "grey97", high = "#B2182B", limits = c(-4, 4),
                             name = expression(log[2]~"use / area")) +
        labs(x = NULL, y = NULL) + theme_si() +
        theme(axis.text.x = element_text(angle = 40, hjust = 1), axis.text.y = element_text(size = 5),
              legend.key.height = unit(3, "mm"), legend.key.width = unit(2, "mm"), axis.line = element_blank())
    } else plot_spacer()
  } else plot_spacer()

  p <- pa + pb + pc + pd + pe +
    plot_layout(design = "AAAAAA\nBBBBBB\nCCDDEE", heights = c(1.25, 0.8, 1.25)) +
    plot_annotation(tag_levels = "a",
      caption = cite("SwimmingIndividuals showcase runs (examples/Showcase)",
                     "trophic level after Odum & Heald (1975) and Pauly et al. (1998)",
                     "von Bertalanffy parameters from SEDAR assessments and FishBase/SeaLifeBase",
                     "Reynolds-number drift after Webb & Weihs (1986) and Fuiman & Batty (1997)",
                     "protected-species interaction rates from examples/ProtectedSpecies/SOURCES.md",
                     "habitat use/availability ratio after Manly et al. (2002)")) &
    theme(plot.tag = element_text(face = "bold", size = 9)) & caption_theme
  save_fig(p, "fig10_capacities", "double", 200)
}

fig_capacities()
