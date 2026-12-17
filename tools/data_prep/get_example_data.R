#!/usr/bin/env Rscript
# =============================================================================
# Fetch the ocean-forcing data of the SwimmingIndividuals examples
# =============================================================================
#
# Each example region ships with a small one-year default forcing in its
# `forcing_1yr/` folder, so the examples run right after cloning; the model
# repeats that year for every simulated year. The full multi-year forcing is
# too large for git. This script downloads it into the directory's `forcing/`
# folder (ignored by git), which the model then uses instead. It checks that
# folder and downloads only the files that are missing there.
#
# Each example data directory holds a small `forcing_spec.csv` that says which
# NOAA CEFI MOM6 variables, area, years and depths it needs.
#
# Source: NOAA CEFI regional MOM6-COBALT hindcast for the Northwest Atlantic
# (NWA12, release r20250715) on AWS Open Data, read in place through its
# kerchunk byte-range references, so only the requested area is downloaded.
#   Ross et al. 2023, GMD 16:6943, doi:10.5194/gmd-16-6943-2023
#
# forcing_spec.csv, one row per request:
#   variables    names from STD_VARS below, `;`-separated
#   bbox         lon0;lon1;lat0;lat1 of the subset
#   years        first;last year
#   zmax         deepest level (m) for 3D variables
#   bin_to_grid  1 = box-average onto the directory's grid.csv (smaller files)
#                0 = keep the native 1/12 degree grid
#   default_year year of the one-year default in forcing_1yr/ (maintainers
#                rebuild it with --default)
#
# Usage (from the repository root, or with paths to the data directories):
#   Rscript tools/data_prep/get_example_data.R                      # every region
#   Rscript tools/data_prep/get_example_data.R examples/SEDAR/GulfOfMexico/data
#   Rscript tools/data_prep/get_example_data.R --default [dirs]     # rebuild forcing_1yr/
# or, in R:
#   source("tools/data_prep/get_example_data.R"); get_example_data("examples/GulfOfMexicoData")
#
# Packages: curl, jsonlite, ncdf4  (install.packages(c("curl", "jsonlite", "ncdf4")))
# SwimmingIndividuals runs this script automatically when a scenario's forcing
# is missing (src/data_manager.jl).
# =============================================================================

suppressPackageStartupMessages({
  library(curl)
  library(jsonlite)
  library(ncdf4)
})

CEFI <- "https://noaa-oar-cefi-regional-mom6-pds.s3.amazonaws.com"
CEFI_RELEASE <- "r20250715"
O2_TO_MGL <- 1.025 * 32000.0   # mol kg-1 -> mg L-1

# name = c(CEFI variable, kind, scale, packing low, packing high, units)
STD_VARS <- list(
  "temp"        = list("thetao",    "3d", 1.0,       -5, 40, "degC"),
  "salt"        = list("so",        "3d", 1.0,        0, 45, "psu"),
  "u"           = list("uo_rotate", "3d", 1.0,       -3,  3, "m s-1"),
  "v"           = list("vo_rotate", "3d", 1.0,       -3,  3, "m s-1"),
  "o2"          = list("o2",        "3d", O2_TO_MGL,  0, 20, "mg L-1"),
  "temp-surf"   = list("tos",       "2d", 1.0,       -5, 40, "degC"),
  "salt-surf"   = list("sos",       "2d", 1.0,        0, 45, "psu"),
  "temp-bottom" = list("tob",       "2d", 1.0,       -5, 40, "degC"),
  "o2-bottom"   = list("btm_o2",    "2d", O2_TO_MGL,  0, 20, "mg L-1")
)

# ---------------------------------------------------------------------------
# Reading CEFI through kerchunk references
# ---------------------------------------------------------------------------
cefi_json <- function(var, freq = "monthly", release = CEFI_RELEASE) {
  tag <- c(r20250715 = "199301-202312", r20230520 = "199301-201912")[[release]]
  sprintf("%s/northwest_atlantic/full_domain/hindcast/%s/regrid/%s/%s.nwa.full.hcast.%s.regrid.%s.%s.json",
          CEFI, freq, release, var, freq, release, tag)
}

s3_url <- function(u) {
  if (startsWith(u, "s3://")) {
    p <- sub("^s3://", "", u); b <- sub("/.*$", "", p); k <- sub("^[^/]*/", "", p)
    return(sprintf("https://%s.s3.amazonaws.com/%s", b, k))
  }
  u
}

.refs_cache <- new.env()
refs <- function(json_url) {
  if (is.null(.refs_cache[[json_url]]))
    .refs_cache[[json_url]] <- fromJSON(rawToChar(fetch_one(json_url)), simplifyVector = FALSE)$refs
  .refs_cache[[json_url]]
}

fetch_one <- function(url, range = NULL, tries = 6) {
  for (a in seq_len(tries)) {
    h <- new_handle()
    if (!is.null(range)) handle_setheaders(h, Range = sprintf("bytes=%.0f-%.0f", range[1], range[2]))
    r <- tryCatch(curl_fetch_memory(url, handle = h), error = function(e) NULL)
    if (!is.null(r) && r$status_code %in% c(200, 206)) return(r$content)
    Sys.sleep(min(30, 2^a))
  }
  stop("download failed: ", url)
}

# Fetch many byte ranges concurrently; returns a list of raw vectors in input order.
fetch_many <- function(reqs, pool = 8) {
  out <- vector("list", length(reqs))
  if (!length(reqs)) return(out)
  todo <- seq_along(reqs)
  for (attempt in 1:6) {
    mp <- new_pool(total_con = pool, host_con = pool)
    for (i in todo) local({
      i <- i
      h <- new_handle()
      handle_setheaders(h, Range = sprintf("bytes=%.0f-%.0f", reqs[[i]]$start, reqs[[i]]$end))
      curl_fetch_multi(reqs[[i]]$url, handle = h, pool = mp,
                       done = function(r) if (r$status_code %in% c(200, 206)) out[[i]] <<- r$content,
                       fail = function(e) NULL)
    })
    multi_run(pool = mp)
    todo <- which(vapply(out, is.null, logical(1)))
    if (!length(todo)) return(out)
    Sys.sleep(min(30, 2^attempt))
  }
  stop(length(todo), " chunk download(s) failed")
}

# Undo the zarr filters (shuffle, zlib) and return numbers (double).
decode_chunk <- function(meta, raw) {
  filters <- meta$filters
  if (!is.null(meta$compressor)) stop("unsupported compressor")
  for (f in rev(filters)) {
    if (f$id == "zlib") {
      raw <- memDecompress(raw, type = "gzip")
    } else if (f$id == "shuffle") {
      es <- f$elementsize
      raw <- as.vector(t(matrix(raw, ncol = es)))
    } else stop("unsupported filter ", f$id)
  }
  dt <- meta$dtype
  size <- as.integer(substr(dt, 3, 3))
  what <- if (substr(dt, 2, 2) == "f") "double" else "integer"
  readBin(raw, what, n = length(raw) %/% size, size = size, endian = "little")
}

# Read a hyperslab. `sl` is a list of c(start, stop) (0-based, stop exclusive) in
# the zarr (C) order, or NULL for the whole axis. The result is an R array with
# the axes reversed (fastest first: lon, lat, [depth], time).
read_var <- function(json_url, name, sl) {
  r <- refs(json_url)
  meta <- fromJSON(r[[paste0(name, "/.zarray")]], simplifyVector = FALSE)
  shape <- unlist(meta$shape); cs <- unlist(meta$chunks); nd <- length(shape)
  sl <- lapply(seq_len(nd), function(k) if (is.null(sl[[k]])) c(0, shape[k]) else sl[[k]])
  odim <- vapply(sl, function(s) s[2] - s[1], numeric(1))
  out <- array(NaN, dim = rev(odim))
  ranges <- lapply(seq_len(nd), function(k) seq(sl[[k]][1] %/% cs[k], (sl[[k]][2] - 1) %/% cs[k]))
  idx <- as.matrix(expand.grid(rev(ranges)))[, nd:1, drop = FALSE]   # C order rows
  keys <- apply(idx, 1, function(v) paste0(name, "/", paste(v, collapse = ".")))
  reqs <- list(); which_req <- integer(0)
  for (i in seq_along(keys)) {
    ref <- r[[keys[i]]]
    if (is.list(ref)) {
      reqs[[length(reqs) + 1]] <- list(url = s3_url(ref[[1]]), start = ref[[2]], end = ref[[2]] + ref[[3]] - 1)
      which_req[i] <- length(reqs)
    } else which_req[i] <- NA
  }
  raws <- fetch_many(reqs)
  for (i in seq_len(nrow(idx))) {
    ref <- r[[keys[i]]]
    if (is.null(ref)) next                                   # absent chunk = fill (NaN)
    raw <- if (!is.na(which_req[i])) raws[[which_req[i]]]
           else if (startsWith(ref, "base64:")) base64_dec(substring(ref, 8)) else charToRaw(ref)
    if (!is.na(which_req[i])) raws[which_req[i]] <- list(NULL)   # free the compressed piece
    chunk <- array(decode_chunk(meta, raw), dim = rev(cs)); rm(raw)
    src <- list(); dst <- list()
    for (k in seq_len(nd)) {
      a <- max(sl[[k]][1], idx[i, k] * cs[k]); b <- min(sl[[k]][2], (idx[i, k] + 1) * cs[k])
      src[[k]] <- (a - idx[i, k] * cs[k] + 1):(b - idx[i, k] * cs[k])
      dst[[k]] <- (a - sl[[k]][1] + 1):(b - sl[[k]][1])
    }
    s_ <- rev(src); d_ <- rev(dst)                           # R order: lon, lat, [depth], time
    if (nd == 1) out[d_[[1]]] <- chunk[s_[[1]]]
    else if (nd == 3) out[d_[[1]], d_[[2]], d_[[3]]] <- chunk[s_[[1]], s_[[2]], s_[[3]]]
    else if (nd == 4) out[d_[[1]], d_[[2]], d_[[3]], d_[[4]]] <- chunk[s_[[1]], s_[[2]], s_[[3]], s_[[4]]]
    else stop("unsupported rank ", nd)
    rm(chunk)
  }
  out
}

# numpy.searchsorted(a, v): number of elements of the sorted vector a below v
searchsorted <- function(a, v) sum(a < v)

# Average the finite source values that fall in each model cell; NaN if none.
bin_average <- function(field, slon, slat, grid) {
  ix <- floor((slon - grid$lon0) / grid$cs); iy <- floor((slat - grid$lat0) / grid$cs)
  d <- dim(field); nsrc <- d[1] * d[2]; rest <- if (length(d) > 2) prod(d[-(1:2)]) else 1
  m <- matrix(field, nrow = nsrc, ncol = rest)
  key <- outer(ix, iy * grid$nx, `+`)                       # cell index (0-based), lon fastest
  ok <- outer(ix >= 0 & ix < grid$nx, iy >= 0 & iy < grid$ny, `&`)
  m <- m[ok, , drop = FALSE]; key <- key[ok]
  fin <- is.finite(m)
  m[!fin] <- 0
  s <- rowsum(m, key, reorder = TRUE); n <- rowsum(fin * 1, key, reorder = TRUE)
  res <- matrix(NaN, nrow = grid$nx * grid$ny, ncol = rest)
  rows <- as.integer(rownames(s)) + 1
  res[rows, ] <- ifelse(n > 0, s / pmax(n, 1), NaN)
  array(res, dim = c(grid$nx, grid$ny, if (length(d) > 2) d[-(1:2)]))
}

read_grid <- function(path) {
  g <- read.csv(path, stringsAsFactors = FALSE, strip.white = TRUE)
  v <- setNames(as.numeric(g$Value), trimws(g$Name))
  grid <- list(lon0 = v[["xllcorner"]], lat0 = v[["yllcorner"]], cs = v[["cellsize"]],
               nx = as.integer(v[["lonres"]]), ny = as.integer(v[["latres"]]))
  grid$lon <- grid$lon0 + (seq_len(grid$nx) - 0.5) * grid$cs
  grid$lat <- grid$lat0 + (seq_len(grid$ny) - 0.5) * grid$cs
  grid
}

f32 <- function(x) readBin(writeBin(x, raw(), size = 4), "double", n = length(x), size = 4)

# ---------------------------------------------------------------------------
# Subset one request of forcing_spec.csv and write one NetCDF per variable
# ---------------------------------------------------------------------------
cefi_subset <- function(out_dir, bbox, years, zmax, variables, grid = NULL, release = CEFI_RELEASE) {
  first <- cefi_json(STD_VARS[[variables[1]]][[1]], release = release)
  lat <- as.vector(read_var(first, "lat", list(NULL)))
  lon <- as.vector(read_var(first, "lon", list(NULL)))
  tt <- as.vector(read_var(first, "time", list(NULL)))
  v3 <- Filter(function(n) STD_VARS[[n]][[2]] == "3d", variables)
  z <- if (length(v3)) as.vector(read_var(cefi_json(STD_VARS[[v3[1]]][[1]], release = release), "z_l", list(NULL))) else 0
  yr <- as.integer(format(as.Date("1993-01-01") + tt, "%Y"))
  it <- which(yr >= years[1] & yr <= years[2]) - 1
  ts <- c(it[1], it[length(it)] + 1)
  xs <- c(max(0, searchsorted(lon, bbox[1]) - 1), min(length(lon), searchsorted(lon, bbox[2]) + 1))
  ys <- c(max(0, searchsorted(lat, bbox[3]) - 1), min(length(lat), searchsorted(lat, bbox[4]) + 1))
  zs <- c(0, searchsorted(z, zmax) + 1)
  olat <- lat[(ys[1] + 1):ys[2]]; olon <- lon[(xs[1] + 1):xs[2]]
  if (!is.null(grid)) { olat <- grid$lat; olon <- grid$lon }
  times <- tt[(ts[1] + 1):ts[2]]

  for (name in variables) {
    spec <- STD_VARS[[name]]
    var <- spec[[1]]; kind <- spec[[2]]; scale <- spec[[3]]; lo <- spec[[4]]; hi <- spec[[5]]; units <- spec[[6]]
    fn <- file.path(out_dir, sprintf("cefi_%s.nc", name))
    if (file.exists(fn)) { message("  ", basename(fn), " already present"); next }
    url <- cefi_json(var, release = release)
    message(sprintf("  CEFI %s -> %s (%d months)", var, basename(fn), length(times)))

    sf <- f32((hi - lo) / 65000.0); ao <- f32((hi + lo) / 2.0)
    ddepth <- if (kind == "3d") ncdim_def("depth", "m", z[(zs[1] + 1):zs[2]], longname = "depth") else NULL
    dims <- c(list(ncdim_def("lon", "degrees_east", f32(olon)), ncdim_def("lat", "degrees_north", f32(olat))),
              if (kind == "3d") list(ddepth),
              list(ncdim_def("time", "days since 1993-01-01", times, unlim = TRUE, calendar = "gregorian")))
    chunks <- c(length(olon), length(olat), if (kind == "3d") zs[2] - zs[1], 1)
    vdef <- ncvar_def(name, units, dims, missval = -32768L, prec = "short",
                      compression = 6, shuffle = TRUE, chunksizes = chunks)
    tmp <- paste0(fn, ".part")
    nc <- nc_create(tmp, vdef, force_v4 = TRUE)
    ok <- FALSE
    tryCatch({
      ncatt_put(nc, name, "scale_factor", sf, prec = "float")
      ncatt_put(nc, name, "add_offset", ao, prec = "float")
      if (kind == "3d") ncatt_put(nc, "depth", "positive", "down")
      ncatt_put(nc, 0, "title", sprintf("NOAA CEFI NWA12 MOM6-COBALT hindcast %s: %s (%d-%d monthly)", release, var, years[1], years[2]))
      ncatt_put(nc, 0, "source", url)
      ncatt_put(nc, 0, "references", "Ross et al. 2023, GMD 16:6943, doi:10.5194/gmd-16-6943-2023; data doi:10.5281/zenodo.7893386")
      # One source chunk of time steps and depth levels at a time keeps memory low.
      chunks_src <- unlist(fromJSON(refs(url)[[paste0(var, "/.zarray")]], simplifyVector = FALSE)$chunks)
      blocks <- function(range, size) {                     # pieces of `range` split at chunk boundaries
        b <- list(); a <- range[1]
        while (a < range[2]) { e <- min(range[2], (a %/% size + 1) * size); b[[length(b) + 1]] <- c(a, e); a <- e }
        b
      }
      zblocks <- if (kind == "3d") blocks(zs, chunks_src[2]) else list(NULL)
      for (tb in blocks(ts, chunks_src[1])) for (zb in zblocks) {
        sl <- if (kind == "3d") list(tb, zb, ys, xs) else list(tb, ys, xs)
        A <- read_var(url, var, sl) * scale
        if (!is.null(grid)) A <- bin_average(A, lon[(xs[1] + 1):xs[2]], lat[(ys[1] + 1):ys[2]], grid)
        A <- pmin(pmax(A, lo), hi)
        P <- round((A - ao) / sf)
        rm(A)
        P[!is.finite(P)] <- -32768
        d <- dim(P)
        start <- if (kind == "3d") c(1, 1, zb[1] - zs[1] + 1, tb[1] - ts[1] + 1) else c(1, 1, tb[1] - ts[1] + 1)
        ncvar_put(nc, name, array(as.integer(P), dim = d), start = start, count = d)
        rm(P); invisible(gc(verbose = FALSE))
      }
      ok <- TRUE
    }, finally = {
      nc_close(nc)
      if (!ok) unlink(tmp)
    })
    file.rename(tmp, fn)
  }
  invisible(TRUE)
}

#' Download whatever forcing files of `data_dir` are missing.
#' default = TRUE builds the one-year default (forcing_1yr/, year `default_year`).
get_example_data <- function(data_dir, default = FALSE) {
  spec_path <- file.path(data_dir, "forcing_spec.csv")
  if (!file.exists(spec_path)) stop("no forcing_spec.csv in ", data_dir)
  spec <- read.csv(spec_path, stringsAsFactors = FALSE, colClasses = "character", strip.white = TRUE)
  out <- file.path(data_dir, if (default) "forcing_1yr" else "forcing")
  dir.create(out, showWarnings = FALSE, recursive = TRUE)
  for (k in seq_len(nrow(spec))) {
    r <- spec[k, ]
    variables <- strsplit(r$variables, ";")[[1]]
    unknown <- setdiff(variables, names(STD_VARS))
    if (length(unknown)) stop("unknown variable(s) in ", spec_path, ": ", paste(unknown, collapse = ", "))
    need <- variables[!file.exists(file.path(out, sprintf("cefi_%s.nc", variables)))]
    if (!length(need)) next
    bbox <- as.numeric(strsplit(r$bbox, ";")[[1]])
    years <- as.integer(strsplit(r$years, ";")[[1]])
    if (default) {
      if (is.null(r$default_year) || !nzchar(r$default_year)) stop("no default_year in ", spec_path)
      years <- rep(as.integer(r$default_year), 2)
    }
    grid <- if (!is.null(r$bin_to_grid) && trimws(r$bin_to_grid) == "1") read_grid(file.path(data_dir, "grid.csv")) else NULL
    message(sprintf("%s: CEFI subset %s, %s, %d-%d, to %s m", data_dir, paste(need, collapse = ", "),
                    r$bbox, years[1], years[2], r$zmax))
    cefi_subset(out, bbox, years, as.numeric(r$zmax), need, grid = grid)
  }
  message(data_dir, ": forcing complete in ", out)
  invisible(out)
}

if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  default <- "--default" %in% args
  args <- setdiff(args, "--default")
  if (!length(args)) {
    args <- dirname(list.files("examples", pattern = "^forcing_spec\\.csv$", recursive = TRUE, full.names = TRUE))
    if (!length(args)) stop("run from the repository root, or give the example data directories")
  }
  for (d in args) get_example_data(d, default = default)
}
