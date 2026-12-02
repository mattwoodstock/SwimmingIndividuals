#!/usr/bin/env python3
"""
Rebuilds examples/RedSnapper/benthic_habitat.nc from the dbSEABED Gulf of
Mexico surficial-sediment grids (gravel, sand, mud, exposed rock + total
uncertainty), exactly mirroring `fetch_dbseabed` in src/seabed.jl, so the
bundled example and the Julia tool produce the same layers:

  gravel/sand/mud = (1 - rock) * re-closed sediment share, hard_bottom = rock,
  values < 0.005 set to 0, box-averaged onto the 0.1 deg example grid;
  coral_reef (illustrative bank locations) is carried over from the existing file.

Usage: python3 build_example_seabed.py <example_dir> <dbseabed_tif_dir>
(GeoTIFFs: https://csdms.colorado.edu/pub/data/dbSEABED/gomex_*.tif)
Requires numpy, netCDF4, tifffile.
"""
import sys, os, numpy as np, netCDF4, tifffile
ex, tifdir = sys.argv[1], sys.argv[2]
NX, NY, CS, LON0, LAT0 = 170, 70, 0.1, -98.0, 24.0
LAYERS = {"gravel": ("codaGVL_idw3d", "codaGVL_TotlSU"), "sand": ("codaSND_idw3d", "codaSND_TotlSU"),
          "mud": ("codaMUD_idw3d", "codaMUD_TotlSU"), "rock": ("rck_idw3d", "rck_idw3d_TotlSU")}

def read(name):
    t = tifffile.TiffFile(os.path.join(tifdir, f"gomex_{name}.tif")); p = t.pages[0]
    a = p.asarray().astype(np.float64)
    nod = float(str(p.tags["GDAL_NODATA"].value).strip("\x00 "))
    a[a == nod] = np.nan
    sx, sy = p.tags["ModelPixelScaleTag"].value[:2]; tie = p.tags["ModelTiepointTag"].value
    lon = tie[3] + (np.arange(a.shape[1]) + 0.5) * sx
    lat = tie[4] - (np.arange(a.shape[0]) + 0.5) * sy
    return a, lon, lat                                   # (row=north->south, col)

def boxavg(a, lon, lat):
    out = np.full((NY, NX), np.nan)
    for j in range(NY):
        y0, y1 = LAT0 + j * CS, LAT0 + (j + 1) * CS
        rows = np.where((lat >= y0) & (lat < y1 - 1e-12))[0]
        for i in range(NX):
            x0, x1 = LON0 + i * CS, LON0 + (i + 1) * CS
            cols = np.where((lon >= x0) & (lon < x1 - 1e-12))[0]
            if len(rows) and len(cols):
                v = a[np.ix_(rows, cols)]
                if np.isfinite(v).any(): out[j, i] = np.nanmean(v)
    return out / 100.0

R = {}
for cls, (val, unc) in LAYERS.items():
    a, lon, lat = read(val); R[cls] = boxavg(a, lon, lat)
    b, _, _ = read(unc); R[cls + "_uncertainty"] = boxavg(b, lon, lat)

rock = R["rock"]; tot = R["gravel"] + R["sand"] + R["mud"]
L = {}
for c in ("gravel", "sand", "mud"):
    v = np.where(np.isfinite(tot) & (tot > 0), (1 - np.clip(np.nan_to_num(rock), 0, 1)) * R[c] / np.where(tot > 0, tot, 1), 0.0)
    L[c] = np.where(v < 0.005, 0.0, v)
L["hard_bottom"] = np.where(np.isfinite(rock) & (rock >= 0.005), np.clip(rock, 0, 1), 0.0)

path = os.path.join(ex, "benthic_habitat.nc")
keep = {}
if os.path.exists(path):
    with netCDF4.Dataset(path) as d:
        if "coral_reef" in d.variables: keep["coral_reef"] = d["coral_reef"][:].astype(float)

o = netCDF4.Dataset(path + ".tmp", "w")
o.title = "Benthic habitat cover for the SwimmingIndividuals Red Snapper example"
o.source = "dbSEABED gridded surficial sediments (gomex): gravel, sand, mud, exposed rock; https://csdms.colorado.edu/pub/data/dbSEABED"
o.references = "Jenkins, C.J. dbSEABED (INSTAAR, University of Colorado); grids distributed by CSDMS."
o.comment = ("gravel+sand+mud = (1 - rock) x re-closed sediment shares; hard_bottom = exposed rock fraction; "
             "coral_reef = ILLUSTRATIVE approximate bank locations; *_uncertainty = dbSEABED total uncertainty (not habitat).")
o.createDimension("lat", NY); o.createDimension("lon", NX)
v = o.createVariable("lat", "f4", ("lat",)); v.units = "degrees_north"; v[:] = LAT0 + (np.arange(NY) + 0.5) * CS
v = o.createVariable("lon", "f4", ("lon",)); v.units = "degrees_east"; v[:] = LON0 + (np.arange(NX) + 0.5) * CS
for k, a in {**keep, **L}.items():
    v = o.createVariable(k, "f4", ("lat", "lon"), zlib=True); v.units = "1"; v.long_name = f"fractional cover of {k}"
    v[:] = np.round(a, 4)
for k, name in (("gravel", "gravel"), ("sand", "sand"), ("mud", "mud"), ("rock", "hard_bottom")):
    v = o.createVariable(f"{name}_uncertainty", "f4", ("lat", "lon"), zlib=True, fill_value=np.float32(np.nan))
    v.units = "1"; v.habitat_layer = 0; v.long_name = f"dbSEABED total uncertainty of {name}"
    v[:] = np.round(R[k + "_uncertainty"], 4)
o.close(); os.replace(path + ".tmp", path)
s = sum(L[c] for c in ("gravel", "sand", "mud", "hard_bottom"))
print("written", path, "| cover sum on data cells: min %.3f max %.3f" % (np.nanmin(s[s > 0]), s.max()))
for k in ("gravel", "sand", "mud", "hard_bottom"): print(f"  {k:12s} domain mean {L[k][s>0].mean():.3f}")
