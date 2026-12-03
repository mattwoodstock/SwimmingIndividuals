#!/usr/bin/env python3
"""
Rebuild the ocean-forcing NetCDF files of an example data directory from the
NOAA CEFI regional MOM6 (NWA12) hindcast on AWS Open Data. This is the
fallback that SwimmingIndividuals runs automatically when a prebuilt data
bundle cannot be downloaded (see src/data_manager.jl).

The data directory must contain `forcing_spec.csv`, one row per request:

    variables,bbox,years,zmax,bin_to_grid
    temp;u;v;o2;salt-surf;temp-bottom;o2-bottom,-81.8;-74.3;24.1;36.8,2014;2023,300,1

  variables    canonical names from si_prep.STD_VARS, `;`-separated
  bbox         lon0;lon1;lat0;lat1 of the subset
  years        first;last year
  zmax         deepest level (m) for 3D variables
  bin_to_grid  1 = box-average onto the data directory's grid.csv (smaller files),
               0 = keep the native 1/12 degree grid

Files are written to <data_dir>/forcing/cefi_<variable>.nc (existing files are kept).

Usage: python3 tools/data_prep/build_forcing.py <data_dir> [cache_dir]
Requirements: tools/data_prep/requirements.txt
"""
import sys, os, csv
sys.path.insert(0, os.path.dirname(__file__))
import si_prep as sp

def grid_from_csv(path):
    g = {r["Name"].strip(): float(r["Value"]) for r in csv.DictReader(open(path))}
    return sp.Grid(lon0=g["xllcorner"], lat0=g["yllcorner"], cs=g["cellsize"], nx=int(g["lonres"]),
                   ny=int(g["latres"]), depthmax=g["depthmax"], depthres=int(g["depthres"]))

def main(data_dir, cache=None):
    spec = os.path.join(data_dir, "forcing_spec.csv")
    out = os.path.join(data_dir, "forcing"); os.makedirs(out, exist_ok=True)
    for r in csv.DictReader(open(spec)):
        V = {k: sp.STD_VARS[k] for k in r["variables"].split(";")}
        bbox = tuple(float(x) for x in r["bbox"].split(";"))
        y0, y1 = (int(x) for x in r["years"].split(";"))
        G = grid_from_csv(os.path.join(data_dir, "grid.csv")) if r.get("bin_to_grid", "0").strip() == "1" else None
        print(f"CEFI subset {list(V)} {bbox} {y0}-{y1} to {r['zmax']} m", flush=True)
        sp.cefi_subset(out, bbox, (y0, y1), float(r["zmax"]), V, bin_to=G)
    print("done")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
