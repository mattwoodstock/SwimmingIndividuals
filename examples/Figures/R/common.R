# =============================================================================
# Shared helpers for the SwimmingIndividuals figure scripts
#   - publication theme, palettes and export (journal column widths, 300+ dpi)
#   - readers for model inputs (grids, NetCDF layers, trait tables)
#   - readers for model outputs (Individual, Population, Mortality, Fishery)
# =============================================================================

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(data.table)
  library(ncdf4)
  library(scales)
})

# ---- locations ---------------------------------------------------------------
# All paths are relative to the repository root; make_figures.R sets the working
# directory there. FIG_DIR is where figures are written.
REPO     <- normalizePath(Sys.getenv("SI_REPO", "."), mustWork = TRUE)
FIG_DIR  <- file.path(REPO, Sys.getenv("SI_FIG_DIR", "images/figures"))
# Showcase outputs: examples/Showcase/<Region>/results unless SI_RESULTS points
# to a directory holding one sub-directory per region.
RES_DIR  <- Sys.getenv("SI_RESULTS", "")
dir.create(FIG_DIR, recursive = TRUE, showWarnings = FALSE)

REGIONS <- c(GulfOfMexico = "Gulf of Mexico", SouthAtlantic = "US South Atlantic",
             Caribbean = "US Caribbean")

# ---- theme -------------------------------------------------------------------
# Sized for print: 7-8 pt text at the final figure width, thin lines, no grey
# panel background. Widths follow common journal columns (single 85 mm,
# 1.5-column 120 mm, double 180 mm).
MM <- 1 / 25.4
WIDTH <- c(single = 85, onehalf = 120, double = 180)

theme_si <- function(base = 7.5) {
  theme_classic(base_size = base, base_family = "sans") %+replace%
    theme(
      axis.line        = element_line(linewidth = 0.3, colour = "grey20"),
      axis.ticks       = element_line(linewidth = 0.3, colour = "grey20"),
      axis.text        = element_text(colour = "grey15", size = rel(0.9)),
      axis.title       = element_text(colour = "grey5"),
      strip.background = element_blank(),
      strip.text       = element_text(face = "bold", hjust = 0, size = rel(0.95),
                                      margin = margin(2, 0, 2, 0)),
      legend.key.size  = unit(3, "mm"),
      legend.text      = element_text(size = rel(0.85)),
      legend.title     = element_text(size = rel(0.9)),
      legend.background = element_blank(),
      panel.grid       = element_blank(),
      plot.title       = element_text(face = "bold", size = rel(1), hjust = 0,
                                      margin = margin(0, 0, 3, 0)),
      plot.tag         = element_text(face = "bold", size = rel(1.25)),
      plot.margin      = margin(3, 4, 3, 3)
    )
}
theme_map <- function(base = 7.5) {
  theme_si(base) %+replace%
    theme(axis.line = element_blank(),
          panel.border = element_rect(fill = NA, colour = "grey30", linewidth = 0.3),
          axis.title = element_blank())
}
theme_set(theme_si())

# Okabe-Ito: distinguishable for common colour-vision deficiencies
OKABE <- c("#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00",
           "#CC79A7", "#000000", "#999999")
pal_n <- function(n) if (n <= length(OKABE)) OKABE[seq_len(n)] else
  grDevices::hcl.colors(n, "Dark 3")

# Fixed colours for the mortality sources, taxa and habitat types so every figure
# uses the same mapping
COL_MORT <- c(Fishing = "#D55E00", Predation = "#0072B2", Starvation = "#E69F00",
              Natural = "#999999", Senescence = "#CC79A7", `Resource predation` = "#56B4E9",
              Bycatch = "#D55E00")
COL_TAXON <- c(Fish = "#0072B2", Shark = "#56B4E9", Crustacean = "#D55E00",
               Mollusc = "#E69F00", `Sea turtle` = "#009E73", `Marine mammal` = "#CC79A7")
COL_HAB <- c(artificial_reef = "#CC79A7", coral_reef = "#D55E00", gravel = "#999999",
             hard_bottom = "#8C510A", mangrove = "#1B7837", mud = "#BFA27A",
             sand = "#F6E8C3", seagrass = "#5AAE61", platform = "#000000")
HAB_LABEL <- c(artificial_reef = "Artificial reef", coral_reef = "Coral reef", gravel = "Gravel",
               hard_bottom = "Hard bottom", mangrove = "Mangrove", mud = "Mud", sand = "Sand",
               seagrass = "Seagrass", platform = "Platform")

# ---- export ------------------------------------------------------------------
#' Save a figure as vector PDF and 300 dpi PNG at a journal width.
save_fig <- function(p, name, width = "double", height = 120, dpi = 300) {
  w <- if (is.character(width)) WIDTH[[width]] else width
  pdf_path <- file.path(FIG_DIR, paste0(name, ".pdf"))
  png_path <- file.path(FIG_DIR, paste0(name, ".png"))
  ggsave(pdf_path, p, width = w, height = height, units = "mm", device = cairo_pdf)
  dev <- if (requireNamespace("ragg", quietly = TRUE)) ragg::agg_png else "png"
  ggsave(png_path, p, width = w, height = height, units = "mm", dpi = dpi, device = dev, bg = "white")
  message("  wrote ", basename(png_path), " (", w, " x ", height, " mm)")
  invisible(png_path)
}

# ---- inputs ------------------------------------------------------------------
read_kv <- function(path) {
  d <- fread(path)
  setNames(as.list(d[[2]]), d[[1]])
}

region_dir <- function(region) file.path(REPO, "examples/SEDAR", region, "data")

#' Grid definition (cell centres) for a region.
region_grid <- function(region) {
  g <- read_kv(file.path(region_dir(region), "grid.csv"))
  g <- lapply(g, as.numeric)
  list(lon = g$xllcorner + (seq_len(g$lonres) - 0.5) * g$cellsize,
       lat = g$yllcorner + (seq_len(g$latres) - 0.5) * g$cellsize,
       depth = (seq_len(g$depthres) - 0.5) * g$depthmax / g$depthres,
       cell = g$cellsize, depthmax = g$depthmax,
       bbox = c(g$xllcorner, g$xurcorner, g$yllcorner, g$yulcorner))
}

#' All 2-D (lon x lat) variables of a NetCDF file as a long data.table.
read_nc_layers <- function(path, vars = NULL, time = NULL) {
  nc <- nc_open(path); on.exit(nc_close(nc))
  lon <- ncvar_get(nc, "lon"); lat <- ncvar_get(nc, "lat")
  vars <- if (is.null(vars)) names(nc$var) else vars
  rbindlist(lapply(vars, function(v) {
    nd <- nc$var[[v]]$ndims
    a <- if (nd == 2) ncvar_get(nc, v) else {
      start <- c(1, 1, if (nd == 4) 1, time %||% 1); count <- c(-1, -1, if (nd == 4) 1, 1)
      ncvar_get(nc, v, start = start, count = count)
    }
    data.table(lon = rep(lon, times = length(lat)), lat = rep(lat, each = length(lon)),
               variable = v, value = as.vector(a))
  }))
}
`%||%` <- function(a, b) if (is.null(a)) b else a

#' Monthly forcing field (lon x lat [x depth] x time) averaged over the given months.
forcing_climatology <- function(region, var, months = 1:12, depth_index = 1) {
  f <- file.path(region_dir(region), "forcing", paste0("cefi_", var, ".nc"))
  if (!file.exists(f)) return(NULL)
  nc <- nc_open(f); on.exit(nc_close(nc))
  lon <- ncvar_get(nc, "lon"); lat <- ncvar_get(nc, "lat")
  nd <- nc$var[[var]]$ndims; nt <- nc$var[[var]]$dim[[nd]]$len
  idx <- which(((seq_len(nt) - 1) %% 12 + 1) %in% months)
  acc <- 0
  for (t in idx) {
    a <- if (nd == 3) ncvar_get(nc, var, start = c(1, 1, t), count = c(-1, -1, 1)) else
      ncvar_get(nc, var, start = c(1, 1, depth_index, t), count = c(-1, -1, 1, 1))
    acc <- acc + a
  }
  data.table(lon = rep(lon, times = length(lat)), lat = rep(lat, each = length(lon)),
             value = as.vector(acc / length(idx)))
}

#' Coastline / land polygons cropped to a bounding box.
land_sf <- function(bbox, pad = 0.5) {
  if (!requireNamespace("rnaturalearthdata", quietly = TRUE) || !requireNamespace("sf", quietly = TRUE)) return(NULL)
  sf::sf_use_s2(FALSE)
  land <- rnaturalearthdata::countries50
  suppressMessages(suppressWarnings(
    sf::st_crop(sf::st_make_valid(land), xmin = bbox[1] - pad, xmax = bbox[2] + pad,
                ymin = bbox[3] - pad, ymax = bbox[4] + pad)))
}
lon_lab <- function(x) paste0(abs(x), "\u00B0", ifelse(x < 0, "W", ifelse(x > 0, "E", "")))
lat_lab <- function(x) paste0(abs(x), "\u00B0", ifelse(x < 0, "S", ifelse(x > 0, "N", "")))
geom_land <- function(bbox) {
  l <- land_sf(bbox)
  if (is.null(l)) return(NULL)
  list(geom_sf(data = l, fill = "grey88", colour = "grey55", linewidth = 0.15, inherit.aes = FALSE),
       coord_sf(xlim = bbox[1:2], ylim = bbox[3:4], expand = FALSE),
       scale_x_continuous(breaks = (function(b) b[b > bbox[1] & b < bbox[2]])(pretty(bbox[1:2], 3)),
                          labels = lon_lab),
       scale_y_continuous(breaks = (function(b) b[b > bbox[3] & b < bbox[4]])(pretty(bbox[3:4], 4)),
                          labels = lat_lab))
}

#' Dominant habitat type per cell (cover >= 0.1) for mapping.
region_habitat <- function(region) {
  h <- read_nc_layers(file.path(region_dir(region), "benthic_habitat.nc"))
  h <- h[is.finite(value) & value > 0]
  h <- h[h[, .I[which.max(value)], by = .(lon, lat)]$V1][value >= 0.1]
  h[, variable := factor(variable, levels = setdiff(names(COL_HAB), "platform"))]
  h
}

#' Combined SEDAR + protected-species trait table, with taxon labels.
species_tables <- function() {
  s <- fread(file.path(REPO, "examples/SEDAR/species_table.csv"), encoding = "UTF-8")
  s[, mr_type := fifelse(is.na(as.numeric(mr_type)), 1, as.numeric(mr_type))]
  s[, `:=`(source = "SEDAR", name = stock,
           taxon = fifelse(group == "HMS shark", "Shark",
                   fifelse(mr_type == 4, "Crustacean", fifelse(mr_type == 5, "Mollusc", "Fish"))))]
  p <- fread(file.path(REPO, "examples/ProtectedSpecies/species_table.csv"), encoding = "UTF-8")
  p[, `:=`(source = "Protected", name = species,
           taxon = fifelse(mr_type == 6, "Sea turtle", "Marine mammal"))]
  cols <- c("region", "name", "taxon", "source", "linf", "k", "t0", "lwr_a", "lwr_b", "lmat", "m",
            "max_age", "max_size", "biomass", "mr_type", "resp", "min_prey", "max_prey")
  out <- rbind(s[, ..cols], p[, ..cols])
  num <- setdiff(cols, c("region", "name", "taxon", "source", "resp"))
  out[, (num) := lapply(.SD, as.numeric), .SDcols = num]
  out[, taxon := factor(taxon, levels = names(COL_TAXON))]
  out[]
}

# ---- outputs -----------------------------------------------------------------
#' Output folder of a showcase region, with the scenario's species names.
showcase <- function(region, res_dir = RES_DIR) {
  scen <- file.path(REPO, "examples/Showcase", region)
  d <- if (nzchar(res_dir)) file.path(res_dir, region) else file.path(scen, "results")
  tr <- fread(file.path(scen, "traits.csv"), encoding = "UTF-8")
  rs <- fread(file.path(REPO, "examples/Showcase", region,
                        fread(file.path(scen, "files.csv"))[File == "resource_trait", Destination]),
              encoding = "UTF-8")
  params <- read_kv(file.path(scen, "params.csv"))
  list(region = region, dir = d, scen = scen, species = tr$SpeciesLong, traits = tr,
       resources = rs$SpeciesLong, params = params,
       start = as.Date(sprintf("%s-%02d-%02d", params$start_year, as.integer(params$start_month),
                               as.integer(params$start_day))),
       dt = as.numeric(params$model_dt), exists = dir.exists(d))
}
step_date <- function(sc, ts) sc$start + (as.numeric(ts) * sc$dt) / 1440

#' Output table written as CSV or as HDF5 (one dataset per column; the model's
#' default, params.csv `output_format`). 64-bit integers are returned as doubles.
read_table <- function(path, select = NULL) {
  if (!grepl("\\.h5$", path)) return(if (is.null(select)) fread(path) else fread(path, select = select))
  h <- hdf5r::H5File$new(path, mode = "r"); on.exit(h$close_all())
  cols <- if (is.null(select)) strsplit(hdf5r::h5attr(h, "columns"), ",")[[1]] else select
  cols <- cols[vapply(cols, function(n) h$exists(n), logical(1))]
  as.data.table(setNames(lapply(cols, function(n) {
    v <- h[[n]]$read(); if (inherits(v, "integer64")) as.numeric(v) else v
  }), cols))
}

#' Individual (agent) snapshots: one row per live agent per output step.
read_individuals <- function(sc, every = 1) {
  f <- list.files(file.path(sc$dir, "Individual"), "^IndividualResults_\\d+_\\d+\\.(csv|h5)$", full.names = TRUE)
  if (!length(f)) return(NULL)
  ts <- as.integer(sub(".*_(\\d+)\\.(csv|h5)$", "\\1", f)); o <- order(ts); f <- f[o]; ts <- ts[o]
  keep <- seq(1, length(f), by = every)
  rbindlist(lapply(keep, function(i) {
    d <- read_table(f[i]); d[, `:=`(ts = ts[i], date = step_date(sc, ts[i]))]; d
  }))[, species := factor(sc$species[Species], levels = sc$species)][]
}

#' Gridded population output of one step (HDF5): Biomass, Abundance
#' [lon, lat, depth, species+resources, size bin], mortality rates F/S/P/O and the
#' Diet matrix.
read_population <- function(sc, ts = NULL, what = c("Biomass", "Diet", "F", "P", "S", "O")) {
  f <- list.files(file.path(sc$dir, "Population"), "^Population_Results_\\d+_\\d+\\.h5$", full.names = TRUE)
  if (!length(f)) return(NULL)
  steps <- as.integer(sub(".*_(\\d+)\\.h5$", "\\1", f))
  if (is.null(ts)) ts <- max(steps)
  h <- hdf5r::H5File$new(f[steps == ts], mode = "r"); on.exit(h$close_all())
  # HDF5.jl writes Julia (column-major) arrays; hdf5r returns them with the
  # dimension order reversed, so reverse it back.
  rd <- function(n) { a <- h[[n]]$read(); if (length(dim(a)) > 1) aperm(a, rev(seq_along(dim(a)))) else a }
  setNames(lapply(what, function(n) if (h$exists(n)) rd(n) else NULL), what)
}
population_steps <- function(sc) {
  f <- list.files(file.path(sc$dir, "Population"), "^Population_Results_\\d+_\\d+\\.h5$")
  sort(as.integer(sub(".*_(\\d+)\\.h5$", "\\1", f)))
}

read_mortality_budget <- function(sc) {
  f <- file.path(sc$dir, "MortalityBudget.csv")
  if (!file.exists(f)) return(NULL)
  d <- fread(f)[stage != "biomass_t"]
  d[, `:=`(date = as.Date(date), species = factor(sc$species[species], levels = sc$species))][]
}
read_mortality_ts <- function(sc) {
  f <- list.files(file.path(sc$dir, "Population"), "^MortalityTimeSeries_\\d+\\.csv$", full.names = TRUE)
  if (!length(f)) return(NULL)
  d <- fread(f[1])
  d[, `:=`(date = step_date(sc, iteration), species = factor(sc$species[species], levels = sc$species))][]
}
read_fishery <- function(sc) {
  f <- list.files(file.path(sc$dir, "Fishery"), "^FisheryResults_\\d+-\\d+\\.csv$", full.names = TRUE)
  if (!length(f)) return(NULL)
  rbindlist(lapply(f, function(x) {
    d <- fread(x); d[, ts := as.integer(sub(".*-(\\d+)\\.csv$", "\\1", x))]; d
  }))[, date := step_date(sc, ts)][]
}
read_structures <- function(sc) {
  f <- file.path(sc$dir, "Structures", "structure_timeline.csv")
  if (file.exists(f)) fread(f) else NULL
}

species_colours <- function(sc) setNames(pal_n(length(sc$species)), short_name(sc$species))

#' Individual snapshots for the first and last output only (files are large).
read_individuals_ends <- function(sc) {
  f <- list.files(file.path(sc$dir, "Individual"), "^IndividualResults_\\d+_\\d+\\.(csv|h5)$", full.names = TRUE)
  if (!length(f)) return(NULL)
  ts <- as.integer(sub(".*_(\\d+)\\.(csv|h5)$", "\\1", f))
  pick <- unique(c(which.min(ts), which.max(ts)))
  rbindlist(lapply(pick, function(i) {
    d <- read_table(f[i], select = c("Species", "X", "Y", "Z", "Length", "Abundance", "Biomass", "Age",
                                "Energy", "Reynolds", "StructureAssoc", "Mature"))
    d[, `:=`(ts = ts[i], date = step_date(sc, ts[i]), when = if (ts[i] == max(ts)) "last" else "first")]
  }))[, species := factor(short_name(sc$species[Species]), levels = short_name(sc$species))][]
}

#' Diet totals over all outputs: predator x prey (summed over space and size bins).
diet_totals <- function(sc) {
  steps <- population_steps(sc)
  if (!length(steps)) return(NULL)
  prey_names <- c(sc$species, sc$resources)
  tot <- NULL
  for (s in steps) {
    D <- read_population(sc, s, "Diet")$Diet
    if (is.null(D)) next
    m <- apply(D, c(4, 5), sum)          # [pred, prey]
    tot <- if (is.null(tot)) m else tot + m
  }
  if (is.null(tot)) return(NULL)
  d <- as.data.table(as.table(tot))
  setnames(d, c("pred", "prey", "g"))
  d[, `:=`(pred = short_name(sc$species[as.integer(pred)]), prey = prey_names[as.integer(prey)])]
  d[, share := g / sum(g), by = pred][]
}

#' Label helper: short species names for crowded axes.
short_name <- function(x) {
  x <- sub(" Sea Turtle$", "", x); x <- sub("Common Bottlenose Dolphin", "Bottlenose dolphin", x)
  x <- sub("West Indian Manatee", "Manatee", x); x <- sub("Kemp's Ridley", "Kemp's ridley", x)
  x
}

# ---- references ----------------------------------------------------------------
# Short citations for figure captions; full references are in examples/Figures/FIGURES.md.
cite <- function(..., width = 175) paste(strwrap(paste0("Sources: ", paste(c(...), collapse = "; "), "."), width), collapse = "\n")
caption_theme <- theme(plot.caption = element_text(size = 5.6, colour = "grey30", hjust = 0,
                                                   margin = margin(4, 0, 0, 0)),
                       plot.caption.position = "plot")
