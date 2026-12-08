# =============================================================================
# Theory figures: the process equations of SwimmingIndividuals, drawn with the
# coefficients the model uses (src/energy.jl, predation.jl, advection.jl,
# movement.jl, fisheries.jl, grazing.jl) and the trait values of the examples.
#   fig01_bioenergetics   metabolism, temperature, assimilation, allocation, growth
#   fig02_processes       feeding, drift, diving, fishing, starvation
# =============================================================================

TAXON_RESP <- data.table(
  taxon = c("Fish", "Crustacean", "Mollusc", "Sea turtle", "Leatherback", "Dolphin", "Manatee"),
  kind  = c("smr", "smr", "smr", "smr", "smr", "fmr", "fmr"),
  a     = c(0.6, 0.202, 0.223, 0.394, 0.79, 200, 60),   # Resp_a (mg O2 d-1) or FMR_coef (kcal kg^-0.75 d-1)
  b     = c(-0.25, 0.814, 0.75, 0.83, 0.83, 0.75, 0.75),
  q     = c(0.069, 0.117, 0.0693, 0.0916, 0.04, 0, 0),
  mmin  = c(0.1, 1, 1, 20, 50, 5e4, 3e4),      # body mass range plotted (g)
  mmax  = c(5e4, 5e3, 3e3, 2e5, 9e5, 4e7, 1.5e6))
COL_RESP <- c(Fish = "#0072B2", Crustacean = "#D55E00", Mollusc = "#E69F00", `Sea turtle` = "#009E73",
              Leatherback = "#56B4E9", Dolphin = "#CC79A7", Manatee = "#999999")

# Standard metabolic cost (J per individual per day) as in energy!: mass-specific
# form when Resp_b < 0 (capped at 2.5 mg O2 g-1 d-1), whole-animal form otherwise;
# mammals use the field metabolic rate. 13.6 J per mg O2; 4184 J per kcal.
smr_J_day <- function(kind, a, b, q, W, T) {
  if (kind == "fmr") return(a * (W / 1000)^0.75 * 4184)
  if (b < 0) pmin(a * W^b, 2.5) * exp(q * T) * W * 13.6
  else pmin(a * W^b * exp(q * T), 2.5 * W * exp(q * T)) * 13.6
}

fig_bioenergetics <- function() {
  # (a) metabolic rate vs body mass at 25 C (mass-specific, log-log)
  d_a <- TAXON_RESP[, {
    W <- 10^seq(log10(mmin), log10(mmax), length.out = 80)
    .(W = W, rate = smr_J_day(kind, a, b, q, W, 25) / W)
  }, by = taxon]
  pa <- ggplot(d_a, aes(W, rate, colour = taxon)) +
    geom_line(linewidth = 0.6) +
    scale_x_log10(labels = label_log(), breaks = 10^seq(-1, 7, 2)) +
    scale_y_log10(labels = label_number(drop0trailing = TRUE)) +
    geom_text(data = d_a[, .SD[which.max(W)], by = taxon], aes(label = taxon), hjust = -0.08, size = 2.2,
              show.legend = FALSE) +
    scale_colour_manual(values = COL_RESP, guide = "none") +
    coord_cartesian(clip = "off") +
    labs(x = "Body mass (g)", y = expression("Metabolic rate (J g"^-1*" d"^-1*")"),
         title = "Metabolic scaling (25 °C)") +
    theme(plot.margin = margin(3, 48, 3, 3))

  # (b) temperature response relative to 20 C
  d_b <- TAXON_RESP[, .(T = seq(5, 32, 0.5)), by = .(taxon, q)][, rel := exp(q * (T - 20))]
  pb <- ggplot(d_b, aes(T, rel, colour = taxon)) +
    annotate("rect", xmin = -Inf, xmax = Inf, ymin = 0.95, ymax = 1.05, fill = "grey93") +
    geom_line(linewidth = 0.6) +
    scale_colour_manual(values = COL_RESP, guide = "none") +
    scale_y_log10(breaks = c(0.25, 0.5, 1, 2, 4)) +
    labs(x = "Temperature (°C)", y = "Rate relative to 20 °C", title = "Thermal sensitivity")

  # (c) fate of consumed energy by taxon (taxon_energetics defaults)
  d_c <- data.table(taxon = c("Fish", "Crustacean", "Mollusc", "Sea turtle", "Marine mammal"),
                    SDA = c(0.15, 0.12, 0.10, 0.10, 0.12), Egestion = c(0.20, 0.15, 0.35, 0.25, 0.10),
                    Excretion = c(0.08, 0.07, 0.08, 0.05, 0.05))
  d_c[, Assimilated := 1 - SDA - Egestion - Excretion]
  d_c <- melt(d_c, id.vars = "taxon", variable.name = "fate", value.name = "frac")
  d_c[, taxon := factor(taxon, levels = rev(c("Fish", "Crustacean", "Mollusc", "Sea turtle", "Marine mammal")))]
  pc <- ggplot(d_c, aes(frac, taxon, fill = fate)) +
    geom_col(width = 0.7, colour = "white", linewidth = 0.2) +
    scale_fill_manual(values = c(SDA = "#E69F00", Egestion = "#8C510A", Excretion = "#F0E442",
                                 Assimilated = "#009E73"), name = NULL) +
    scale_x_continuous(labels = label_percent(), expand = c(0, 0)) +
    labs(x = "Share of consumed energy", y = NULL, title = "Assimilation") +
    theme(legend.position = "bottom", legend.key.size = unit(2.5, "mm")) +
    guides(fill = guide_legend(nrow = 2))

  # (d) allocation of surplus energy with length (red snapper traits)
  L <- seq(100, 1000, 5); L50 <- 283; Lmax <- 1000   # Gulf red snapper, SEDAR 74
  ramp <- pmin(pmax((L - L50) / (Lmax - L50), 0), 1)^2
  d_d <- rbind(data.table(L = L, frac = ifelse(L < L50, 0, 0.9 * ramp), mode = "Indeterminate (fish)"),
               data.table(L = L, frac = ifelse(L < 180, 0, 1), mode = "Determinate (queen conch)"))
  pd <- ggplot(d_d, aes(L, frac, linetype = mode)) +
    geom_line(linewidth = 0.6) +
    geom_vline(xintercept = L50, linewidth = 0.25, colour = "grey50") +
    annotate("text", x = L50, y = 0.5, label = "italic(L)[50]~(red~snapper)", parse = TRUE, hjust = -0.08, size = 2.2) +
    scale_y_continuous(labels = label_percent()) +
    scale_linetype_manual(values = c("solid", "22"), name = NULL) +
    labs(x = "Length (mm)", y = "Surplus to reproduction", title = "Energy allocation") +
    theme(legend.position = "bottom") + guides(linetype = guide_legend(nrow = 2))

  # (e) molt-step growth vs continuous growth (spiny lobster): mass accrues
  # continuously along von Bertalanffy, length jumps by Molt_Increment when the
  # mass supports it
  linf <- 183; k <- 0.24; t0 <- 0.44; inc <- 0.07   # SEDAR 8 update; Molt_Increment
  t <- seq(0.5, 12, by = 1 / 52)
  Lc <- linf * (1 - exp(-k * (t - t0)))
  Lm <- numeric(length(t)); Lm[1] <- Lc[1]
  for (i in 2:length(t)) Lm[i] <- if (Lc[i] >= Lm[i - 1] * (1 + inc)) Lm[i - 1] * (1 + inc) else Lm[i - 1]
  d_e <- rbind(data.table(t = t, L = Lc, mode = "Continuous (fish)"),
               data.table(t = t, L = Lm, mode = "Molting (crustacean)"))
  pe <- ggplot(d_e, aes(t, L, colour = mode)) +
    geom_step(data = d_e[mode != "Continuous (fish)"], linewidth = 0.6) +
    geom_line(data = d_e[mode == "Continuous (fish)"], linewidth = 0.4, linetype = "22") +
    scale_colour_manual(values = c(`Continuous (fish)` = "grey30", `Molting (crustacean)` = "#D55E00"), name = NULL) +
    labs(x = "Age (y)", y = "Carapace length (mm)", title = "Growth by molting") +
    theme(legend.position = c(0.98, 0.02), legend.justification = c(1, 0))

  # (f) intake: Holling type II for resource predators and habitat grazing
  N <- seq(0, 5, 0.02)
  # Holling II a N / (1 + a h N) saturates at 1/h; grazing C / (C + Graze_Half)
  x <- seq(0, 1, 0.005)
  d_f <- rbind(data.table(x = x, y = (20 * x) / (1 + 20 * x), curve = "Predation (type II, a h = 20)"),
               data.table(x = x, y = x / (x + 0.2), curve = "Grazing (Graze_Half = 0.2)"))
  pf <- ggplot(d_f, aes(x, y, colour = curve)) +
    geom_hline(yintercept = 1, linewidth = 0.2, linetype = "22") +
    geom_line(linewidth = 0.6) +
    scale_colour_manual(values = c("#5AAE61", "#0072B2"), name = NULL) +
    scale_y_continuous(limits = c(0, 1.02)) +
    labs(x = "Prey density / habitat cover (relative)", y = "Intake / maximum intake",
         title = "Functional response") +
    theme(legend.position = c(0.98, 0.02), legend.justification = c(1, 0))

  p <- (pa | pb | pc) / (pd | pe | pf) +
    plot_annotation(tag_levels = "a", caption = cite(
      "(a,b) fish: Clarke & Johnston 1999; crustacean: Crear & Forteath 2000; sea turtles: Wallace & Jones 2008; mammals: Kleiber 1947, Irvine 1983",
      "(c) Kitchell et al. 1977, Hanson et al. 1997",
      "(d) Gulf red snapper L50 from SEDAR 74; queen conch from SEDAR 14",
      "(e) Hartnoll 1982; spiny lobster growth from the SEDAR 8 update (FWC 2010)",
      "(f) Holling 1959")) &
    theme(plot.tag.position = c(0, 1)) & caption_theme
  save_fig(p, "fig01_bioenergetics", "double", 120)
}

fig_processes <- function() {
  sp <- species_tables()

  # (a) prey-size windows: prey length as a share of predator length
  # (Min_Prey-Max_Prey), with the diet each predator is restricted to
  pick <- c("Red Snapper", "Gag", "King Mackerel", "Gulf Menhaden", "Spiny Lobster", "Kemp's Ridley Sea Turtle",
            "Leatherback Sea Turtle", "Common Bottlenose Dolphin", "Sperm Whale", "Rice's Whale")
  w <- unique(sp[name %in% pick, .(name, taxon, min_prey, max_prey)], by = "name")
  w[, name := factor(short_name(name), levels = rev(short_name(pick)))]
  pa <- ggplot(w, aes(y = name, colour = taxon)) +
    geom_segment(aes(x = pmax(min_prey, 1e-4), xend = max_prey, yend = name), linewidth = 1.6, lineend = "round") +
    scale_x_log10(labels = label_percent(accuracy = 0.1, drop0trailing = TRUE), breaks = c(1e-3, 1e-2, 0.1, 1)) +
    scale_colour_manual(values = COL_TAXON, name = NULL) +
    labs(x = "Prey length / predator length", y = NULL, title = "Prey-size windows") +
    theme(legend.position = "bottom", legend.key.size = unit(2, "mm")) +
    guides(colour = guide_legend(nrow = 2))

  # (b) passive drift fraction vs body length (Reynolds weighting, 20 C)
  nu <- 1.05 * 1.79e-6 / (1 + 0.0337 * 20 + 0.000221 * 20^2)
  Lmm <- 10^seq(0, 3.3, length.out = 200)
  d_b <- rbindlist(lapply(c(1, 2, 4), function(bls) {
    U <- bls * Lmm / 1000; Re <- U * Lmm / 1000 / nu
    data.table(L = Lmm, w = 1 / (1 + (Re / 300)^2), bls = paste(bls, "BL s⁻¹"))
  }))
  pb <- ggplot(d_b, aes(L, w, linetype = bls)) +
    geom_line(linewidth = 0.5) +
    annotate("text", x = 1.2, y = 0.8, label = "viscous:\ndrifts", size = 2.2, hjust = 0) +
    annotate("text", x = 1500, y = 0.2, label = "inertial:\nholds station", size = 2.2, hjust = 1) +
    scale_x_log10(labels = label_comma()) +
    scale_y_continuous(labels = label_percent()) +
    scale_linetype_manual(values = c("solid", "42", "12"), name = "Cruising speed") +
    labs(x = "Body length (mm)", y = "Passive share of current", title = "Reynolds-weighted drift") +
    theme(legend.position = c(0.98, 0.98), legend.justification = c(1, 1))

  # (c) dive cycles of air breathers (dive_action! rules: 5 m min-1 vertical speed,
  # bottom time = Dive_Interval, surface recovery = Surface_Interval)
  dive <- function(name, dmax, bottom, surface, cycles = 3) {
    out <- list(); t <- 0; z <- 0
    for (i in seq_len(cycles)) {
      d <- dmax * c(0.85, 1, 0.75)[i]
      out[[length(out) + 1]] <- data.table(t = c(t, t + d / 5, t + d / 5 + bottom, t + 2 * d / 5 + bottom,
                                                  t + 2 * d / 5 + bottom + surface), z = c(0, d, d, 0, 0))
      t <- t + 2 * d / 5 + bottom + surface
    }
    rbindlist(out)[, species := name]
  }
  d_c <- rbind(dive("Bottlenose dolphin", 30, 2, 1, 8), dive("Loggerhead", 60, 25, 2, 2),
               dive("Sperm whale", 550, 45, 10, 1))
  d_c <- d_c[t <= 240]
  d_c[, species := factor(species, levels = c("Bottlenose dolphin", "Loggerhead", "Sperm whale"))]
  pc <- ggplot(d_c, aes(t, z, colour = species)) +
    geom_path(linewidth = 0.5) +
    facet_wrap(~species, ncol = 1, scales = "free_y") +
    scale_y_reverse() +
    scale_colour_manual(values = c(`Bottlenose dolphin` = "#CC79A7", Loggerhead = "#009E73", `Sperm whale` = "#0072B2"), guide = "none") +
    labs(x = "Time (min)", y = "Depth (m)", title = "Dive cycles") +
    theme(strip.text = element_text(size = rel(0.85), face = "plain"))

  # (d) fishing: logistic selectivity, minimum size and depth-dependent release mortality
  L <- seq(100, 900, 2)
  sel <- 1 / (1 + exp(-0.03 * (L - 0.8 * 406)))
  d_d <- data.table(L = L, Selected = sel, Retained = sel * (L >= 406), Released = sel * (L < 406))
  d_d <- melt(d_d, id.vars = "L")
  pd1 <- ggplot(d_d, aes(L, value, colour = variable, linewidth = variable)) +
    geom_line() +
    scale_linewidth_manual(values = c(Selected = 1.6, Retained = 0.55, Released = 0.55), guide = "none") +
    geom_vline(xintercept = 406, linewidth = 0.25, linetype = "22") +
    scale_colour_manual(values = c(Selected = "grey80", Retained = "#D55E00", Released = "#56B4E9"), name = NULL) +
    labs(x = "Length (mm)", y = "Probability", title = "Selectivity") +
    theme(legend.position = c(0.98, 0.35), legend.justification = c(1, 0))
  z <- seq(0, 120, 1)
  d_e <- data.table(z = z, pdead = pmin(0.10 + 0.003 * z, 1))
  pd2 <- ggplot(d_e, aes(z, pdead)) + geom_line(linewidth = 0.55, colour = "#56B4E9") +
    scale_y_continuous(labels = label_percent(), limits = c(0, 0.5)) +
    labs(x = "Capture depth (m)", y = "Release mortality", title = "Release mortality")

  # (e) gut evacuation and graded starvation
  T <- seq(5, 32, 0.5)
  d_f <- data.table(T = T, h = 1 / (0.053 * exp(0.073 * T)))
  pe <- ggplot(d_f, aes(T, -log(0.5) * h)) + geom_line(linewidth = 0.55, colour = "#E69F00") +
    labs(x = "Temperature (°C)", y = "Gut half-emptying time (h)", title = "Gut evacuation")
  def <- seq(0, 1.2, 0.01)
  pf <- ggplot(data.table(def = def, dead = pmin(def, 1)), aes(def, dead)) +
    geom_line(linewidth = 0.55, colour = "#E69F00") +
    geom_hline(yintercept = 1, linewidth = 0.2, linetype = "22") +
    scale_x_continuous(labels = label_percent(), breaks = c(0, 0.5, 1)) + scale_y_continuous(labels = label_percent()) +
    labs(x = "Deficit / reserve", y = "Share of school dying", title = "Graded starvation")

  p <- (pa | pb | pc) / (pd1 | pd2 | pe | pf) +
    plot_annotation(tag_levels = "a", caption = cite(
      "(a) traits from SEDAR assessments, FishBase and SeaLifeBase (examples/*/species_table.csv)",
      "(b) Webb & Weihs 1986, Fuiman & Webb 1988, Fuiman & Batty 1997",
      "(c) Watwood et al. 2006 (sperm whale), Wallace & Jones 2008 (turtles)",
      "(d,e) logistic selectivity and depth-dependent release mortality as in SEDAR assessments; Rummer & Bennett 2005",
      "(f) Elliott & Persson 1978",
      "(g) this model (graded starvation)")) &
    theme(plot.tag.position = c(0, 1)) & caption_theme
  save_fig(p, "fig02_processes", "double", 125)
}

fig_bioenergetics()
fig_processes()
