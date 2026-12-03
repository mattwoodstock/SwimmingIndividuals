## Data Downloads

All downloaders subset the data to your region, depths and dates, cache the result locally, and write files the model reads directly. Each is driven by a small `key,value` CSV.

### Ocean Models: `fetch_ocean_data(config_csv)`

| `source` | Data | Access |
|---|---|---|
| `cefi` | NOAA CEFI regional MOM6-COBALT (Northwest Atlantic incl. Gulf of America/Mexico, Northeast Pacific, Pacific Islands): monthly 3D T, S, u, v, O₂; bottom fields; NPP; daily surface/bottom fields | Julia-native byte-range reads from AWS Open Data through CEFI's kerchunk references; no login |
| `hycom` | HYCOM GOFS 3.1 / ESPC | THREDDS NetCDF Subset Service, requested in chunks |
| `glorys` | Copernicus Marine GLORYS12 reanalysis | Official `copernicusmarine` command-line tool (free account; run `copernicusmarine login` once) |
| `opendap` | Any OPeNDAP/THREDDS dataset | `url` and `var_<name>` keys |

Common keys: `lon_min`, `lon_max`, `lat_min`, `lat_max`, `depth_max`, `start_date`, `end_date`, `variables` (a comma list of `temp, salt, u, v, w, o2, temp-bottom, salt-bottom, o2-bottom, temp-surf, ssh, npp, chl, bathymetry`), `output` (cache NetCDF), `forcing_csv` (mapping written for `files.csv`) and `overwrite`.

CEFI-specific keys: `region`, `experiment` (`hindcast`, `seasonal_reforecast`, `decadal_forecast`, `multi_decadal_outlook`, …), `frequency` (`monthly` for 3D, `daily` for 2D) and `release`. O₂ is converted from mol kg⁻¹ to mg L⁻¹.

```julia
fetch_ocean_data("examples/SEDAR/GulfOfMexico/data_prep/ocean_fetch.csv")         # CEFI MOM6 2019-2021
fetch_ocean_data("examples/SEDAR/GulfOfMexico/data_prep/ocean_fetch_hycom.csv")   # HYCOM
fetch_ocean_data("examples/SEDAR/GulfOfMexico/data_prep/ocean_fetch_glorys.csv")  # GLORYS
```

### Seabed Sediments: `fetch_dbseabed(config_csv)`

Downloads the **dbSEABED** gridded surficial-sediment products (C. Jenkins, INSTAAR, University of Colorado; distributed by CSDMS). These are gravel, sand and mud percentages plus exposed-rock percentage, each with a total-uncertainty grid. It writes model-grid habitat layers:

* `gravel`, `sand`, `mud` = (1 − rock) × each class's share, after re-closing the shares to sum to 1;
* `hard_bottom` (or `rock_type`) = the exposed-rock fraction;
* `<type>_uncertainty`: informational, not used as a habitat.

Keys: `region` (default `gomex`), `base_url`, `cache_dir`, `grid`, `output`, `keep_layers` (layers to carry over from an existing raster, e.g. `coral_reef`), `keep_from`, `rock_type` and `min_cover`.

The GeoTIFFs are read by a built-in reader (`read_geotiff`) for single-band, strip- or tile-organized, uncompressed or Deflate rasters, so no GDAL installation is needed.

### Oil and Gas Platforms: `import_boem_platforms(boem_csv, out_csv; fate)`

Converts a BOEM platform/structure export into `structures.csv`. Column names are matched loosely; height defaults to water depth. Use `fate = "reefed"` to model Rigs-to-Reefs.

Source: [`src/ocean_fetch.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/ocean_fetch.jl), [`src/seabed.jl`](https://github.com/mattwoodstock/SwimmingIndividuals/blob/main/src/seabed.jl)

### Example Data-Preparation Toolkit (`tools/data_prep/si_prep.py`)

The bundled example inputs are built by Python scripts in each `examples/*/data_prep/` folder, using a shared toolkit:

| Function | Data |
|---|---|
| `cefi_subset` | NOAA CEFI MOM6 hindcast subsets on the source grid (or box-averaged to the model grid). Written as int16-packed, compressed NetCDF with one record per chunk, so each step reads one small chunk. |
| `etopo_bathymetry` | ETOPO 2022 15 arc-second depth on the model grid, with an ocean-fraction land mask |
| `polygon_cover` | Habitat polygons (FWC Unified Florida Reef Tract Map, NOAA NCCOS PR/USVI maps, …) as fractional cover |
| `sediments_from_usseabed` | USGS usSEABED gravel/sand/mud/rock samples, interpolated by inverse-distance weighting |
| `dbseabed_layers` | dbSEABED Gulf of Mexico sediment grids (the same layers as `fetch_dbseabed`) |
| `zone_masks`, `eez_from_usseabed_arcs` | Zone masks from boxes or polygons, including the US EEZ |

**Why NetCDF:** with per-record chunking and packing, a step's read touches one compressed chunk, and only the current and next records are held in memory. Formats such as Zarr help mainly with cloud and parallel access to very large archives (the CEFI fetcher already reads that way).
