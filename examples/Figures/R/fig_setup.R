# =============================================================================
# Model set-up figures (inputs only)
#   fig04_domains     the three regional domains: bathymetry, benthic habitat,
#                     management zones (one row per region)
#   fig05_forcing     ocean forcing (CEFI MOM6): winter/summer surface temperature,
#                     summer bottom temperature and bottom oxygen
#   fig06_life_history  life-history traits of the 71 SEDAR stocks and 17
#                     protected species examples
# =============================================================================

region_bathy <- function(region) {
  b <- read_nc_layers(file.path(region_dir(region), "bathymetry.nc"), "depth")
  b[value <= 0 | !is.finite(value), value := NA]
  b
}


region_zones <- function(region) {
  f <- file.path(region_dir(region), "fishery_zones.nc")
  z <- read_nc_layers(f)[is.finite(value) & value > 0.5]
  # broad regional management areas are drawn as outlines; closed areas filled
  z[, kind := fifelse(variable %in% c("west_florida_shelf", "western_gulf", "us_eez"), "area", "closure")]
  z
}

fig_domains <- function() {
  rows <- lapply(names(REGIONS), function(region) {
    g <- region_grid(region); bb <- g$bbox
    b <- region_bathy(region)
    asp <- (bb[4] - bb[3]) / (bb[2] - bb[1])
    pb <- ggplot(b[!is.na(value)], aes(lon, lat, fill = value)) +
      geom_raster() +
      geom_contour(aes(z = value), breaks = c(50, 200, 1000), colour = "white", linewidth = 0.12) +
      geom_land(bb) +
      scale_fill_viridis_c(option = "mako", direction = -1, trans = "log10", name = "Depth (m)",
                           breaks = c(10, 100, 1000), labels = label_comma(), limits = c(5, 5000), oob = squish) +
      labs(title = REGIONS[[region]]) + theme_map()
    h <- region_habitat(region)
    ph <- ggplot(h, aes(lon, lat, fill = variable)) + geom_raster() + geom_land(bb) +
      scale_fill_manual(values = COL_HAB[names(COL_HAB) != "platform"], labels = HAB_LABEL, name = "Dominant\nhabitat", drop = FALSE) +
      labs(title = "Benthic habitat") + theme_map()
    z <- region_zones(region)
    pz <- ggplot() +
      geom_raster(data = b[!is.na(value)], aes(lon, lat), fill = "grey95") +
      geom_raster(data = z[kind == "closure"], aes(lon, lat, fill = variable), alpha = 0.9) +
      geom_land(bb) +
      scale_fill_manual(values = grDevices::hcl.colors(max(3, uniqueN(z[kind == "closure", variable])), "Dark 3"),
                        name = REGIONS[[region]], labels = function(x) tools::toTitleCase(gsub("_", " ", x))) +
      labs(title = "Management zones") + theme_map() +
      theme(legend.key.size = unit(2.2, "mm"), legend.text = element_text(size = 5.5))
    list(pb, ph, pz, asp)
  })
  # one row per region; heights follow each domain's aspect ratio
  heights <- sapply(rows, `[[`, 4)
  p <- wrap_plots(unlist(lapply(rows, `[`, 1:3), recursive = FALSE), ncol = 3, byrow = TRUE,
                  heights = heights) +
    plot_layout(guides = "collect") +
    plot_annotation(tag_levels = "a", caption = cite(
      "bathymetry ETOPO 2022 (NOAA NCEI 2022)",
      "habitat dbSEABED (Jenkins 1997), usSEABED (Reid et al. 2005; Buczkowski et al. 2006), FWC Unified Florida Reef Tract Map v2.2, NOAA NCCOS (Kendall et al. 2001), UNEP-WCMC et al. 2021",
      "management zones are approximate boxes; land: Natural Earth")) &
    theme(legend.position = "right") & caption_theme
  # Habitat legend is shared; zone legends differ by region (kept per panel)
  save_fig(p, "fig04_domains", "double", 190)
}

fig_forcing <- function() {
  panels <- list()
  for (region in names(REGIONS)) {
    bb <- region_grid(region)$bbox
    f <- list(
      list("temp", 1:3, 1, "Surface T, Jan–Mar", "temp"),
      list("temp", 7:9, 1, "Surface T, Jul–Sep", "temp"),
      list("temp-bottom", 7:9, 1, "Bottom T, Jul–Sep", "temp"),
      list("o2-bottom", 7:9, 1, "Bottom O₂, Jul–Sep", "o2"))
    for (k in seq_along(f)) {
      d <- forcing_climatology(region, f[[k]][[1]], months = f[[k]][[2]])
      if (is.null(d)) { panels[[length(panels) + 1]] <- plot_spacer(); next }
      d <- d[is.finite(value)]
      sc <- if (f[[k]][[5]] == "temp")
        scale_fill_viridis_c(option = "inferno", limits = c(4, 31), oob = squish, name = "°C") else
        scale_fill_gradientn(colours = c("#67001F", "#D6604D", "#FDDBC7", "#D1E5F0", "#2166AC"),
                             limits = c(0, 7), oob = squish, name = "mg L⁻¹")
      panels[[length(panels) + 1]] <- ggplot(d, aes(lon, lat, fill = value)) + geom_raster() +
        geom_land(bb) + sc +
        labs(title = if (region == names(REGIONS)[1]) f[[k]][[4]] else NULL,
             subtitle = if (k == 1) REGIONS[[region]] else NULL) +
        theme_map() + theme(plot.subtitle = element_text(face = "bold", size = 7))
    }
  }
  p <- wrap_plots(panels, ncol = 4, byrow = TRUE) +
    plot_layout(guides = "collect") + plot_annotation(
      tag_levels = "a",
      caption = cite("NOAA CEFI MOM6-COBALT NWA12 hindcast (Ross et al. 2023), 2014–2023 monthly means regridded to the model grid",
                     "land: Natural Earth")) & caption_theme
  save_fig(p, "fig05_forcing", "double", 150)
}

fig_life_history <- function() {
  sp <- species_tables()
  sp <- unique(sp, by = c("name", "linf", "k"))      # one row per distinct life history

  # (a) von Bertalanffy growth, length relative to L-infinity vs age relative to max age
  g <- sp[is.finite(linf) & is.finite(k), .(age = seq(0, max_age, length.out = 60)),
          by = .(name, taxon, linf, k, t0, max_age)]
  g[, L := pmax(0, linf * (1 - exp(-k * (age - t0))))]
  pa <- ggplot(g, aes(age, L / 10, group = name, colour = taxon)) +
    geom_line(linewidth = 0.3, alpha = 0.8) +
    scale_x_continuous(trans = "sqrt", breaks = c(1, 5, 10, 20, 40, 70)) +
    scale_y_log10(labels = label_comma()) +
    scale_colour_manual(values = COL_TAXON, name = NULL) +
    labs(x = "Age (y)", y = "Length (cm)", title = "Growth curves")

  # (b) life-history space: K vs L-infinity
  pb <- ggplot(sp, aes(linf / 10, k, colour = taxon)) +
    geom_point(size = 1.1, alpha = 0.85) +
    scale_x_log10(labels = label_comma()) + scale_y_log10() +
    scale_colour_manual(values = COL_TAXON, guide = "none") +
    labs(x = expression(italic(L)[infinity]~"(cm)"), y = expression(italic(K)~"(y"^-1*")"),
         title = "Growth parameters")

  # (c) Beverton-Holt invariants: M/K and L50/L-infinity
  pc <- ggplot(sp[is.finite(m) & m > 0], aes(m / k, lmat / linf, colour = taxon)) +
    annotate("rect", xmin = 1.2, xmax = 2, ymin = 0.55, ymax = 0.75, fill = "grey92") +
    annotate("text", x = 1.55, y = 0.77, label = "typical\nteleost", size = 2, lineheight = 0.9, vjust = 0) +
    geom_point(size = 1.1, alpha = 0.85) +
    scale_x_log10() +
    scale_colour_manual(values = COL_TAXON, guide = "none") +
    labs(x = expression(italic(M)/italic(K)), y = expression(italic(L)[50]/italic(L)[infinity]),
         title = "Life-history invariants")

  # (d) modelled biomass by region and taxon
  bm <- fread(file.path(REPO, "examples/SEDAR/species_table.csv"))
  area <- c(GulfOfMexico = 1.435e6, SouthAtlantic = 9.33e5,
            Caribbean = (12 * 111.32) * (17 * 111.32 * cos(16 * pi / 180)))
  all <- species_tables()
  all[, t := biomass * area[region]]
  d <- all[, .(t = sum(t, na.rm = TRUE), n = .N), by = .(region, taxon)]
  d[, region := factor(REGIONS[region], levels = REGIONS)]
  pd <- ggplot(d, aes(taxon, t / 1000, colour = taxon)) +
    geom_segment(aes(xend = taxon, y = 0.1, yend = t / 1000), linewidth = 2.2) +
    geom_text(aes(label = n), vjust = -0.6, size = 2, colour = "grey20") +
    facet_wrap(~region, nrow = 1) +
    scale_y_log10(labels = label_comma(drop0trailing = TRUE), limits = c(0.1, NA),
                  expand = expansion(c(0, 0.15))) +
    scale_colour_manual(values = COL_TAXON, guide = "none") +
    labs(x = NULL, y = "Initial biomass (kt)", title = "Modelled stocks by region (number of examples above bar)") +
    theme(axis.text.x = element_text(angle = 40, hjust = 1))

  p <- ((pa | pb | pc) + plot_layout(guides = "collect")) / pd +
    plot_layout(heights = c(1, 0.9)) +
    plot_annotation(tag_levels = "a", caption = cite(
      "growth and maturity from SEDAR assessments, FishBase (Froese & Pauly 2024) and SeaLifeBase (Palomares & Pauly 2024)",
      "protected species from Avens et al. 2009, 2015, 2017, Goshe et al. 2010 and NOAA marine mammal SARs",
      "(a) von Bertalanffy 1938; (c) Beverton & Holt 1959, Charnov 1993")) &
    theme(legend.position = "right") & caption_theme
  save_fig(p, "fig06_life_history", "double", 135)
}

fig_domains()
fig_forcing()
fig_life_history()
