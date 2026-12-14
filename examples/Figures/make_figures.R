#!/usr/bin/env Rscript
# =============================================================================
# Make the SwimmingIndividuals figures (PDF + 300 dpi PNG in images/figures/).
#
#   Rscript examples/Figures/make_figures.R              # every figure
#   Rscript examples/Figures/make_figures.R theory setup # chosen groups
#
# Groups: theory, methods, setup (inputs only); results, capacities (need the
# showcase runs: julia --project -t auto run_scenario.jl examples/Showcase/<Region>,
# outputs in examples/Showcase/<Region>/results).
# Environment variables: SI_RESULTS (a folder with one results folder per region), SI_FIG_DIR
# (default images/figures). Run from the repository root.
#
# R packages: ggplot2 (>= 3.4), patchwork, data.table, ncdf4, scales, sf,
# rnaturalearthdata, hdf5r, ragg (optional, for PNG).
# =============================================================================

invisible(Sys.setlocale("LC_CTYPE", if (.Platform$OS.type == "windows") "English_United States.utf8" else "C.UTF-8"))
here <- local({
  a <- commandArgs(FALSE); f <- sub("^--file=", "", a[grep("^--file=", a)])
  if (length(f)) dirname(normalizePath(f)) else file.path(getwd(), "examples/Figures")
})
Sys.setenv(SI_REPO = Sys.getenv("SI_REPO", normalizePath(file.path(here, "../.."))))
src_utf8 <- function(f) eval(parse(file.path(here, "R", f), encoding = "UTF-8"), envir = globalenv())

groups <- commandArgs(TRUE)
all_groups <- c("theory", "methods", "setup", "results", "capacities")
if (!length(groups)) groups <- all_groups
stopifnot(all(groups %in% all_groups))

src_utf8("common.R")
for (g in groups) {
  message("== ", g)
  src_utf8(paste0("fig_", g, ".R"))
}
message("Figures in ", FIG_DIR)
