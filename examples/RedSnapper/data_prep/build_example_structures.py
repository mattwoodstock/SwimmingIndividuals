#!/usr/bin/env python3
"""
Builds the ILLUSTRATIVE benthic-structure inputs for the Red Snapper example:

  benthic_habitat.nc                 ILLUSTRATIVE coral_reef cover (bank locations) on the
                                     0.1 deg example grid; build_example_seabed.py then
                                     adds dbSEABED gravel / sand / mud / hard_bottom
  structures.csv                     baseline point features (oil & gas platforms,
                                     artificial reefs) with install/removal dates
  structures_decom_removal.csv       scenario: accelerated decommissioning in 2020,
                                     platforms fully removed
  structures_decom_reefing.csv       scenario: same removals, but platforms are
                                     toppled in place (Rigs-to-Reefs) + new
                                     artificial reef deployments

IMPORTANT: features are SYNTHETIC. Natural banks are placed at their approximate
real locations (Flower Garden Banks, Stetson Bank, Florida Middle Grounds,
Madison-Swanson, Pinnacles trend, Pulley Ridge), and platforms / artificial reef
permit areas follow the real broad-scale pattern (LA/TX shelf, AL/FL/MS reef
zones) on the MOM6 bathymetry, but individual positions and dates are random.
For research use replace them with BOEM platform data (see
`import_boem_platforms` in src/ocean_fetch.jl), state artificial reef program
inventories, and a hard-bottom map (e.g. usSEABED, FWRI).

Usage: python3 build_example_structures.py <example_dir>
"""
import sys, os, numpy as np, netCDF4, datetime as dt

ex = sys.argv[1]
rng = np.random.default_rng(20190101)
f = netCDF4.Dataset(os.path.join(ex, "ocean_forcing_2019.nc"))
lon = f["lon"][:].astype(float); lat = f["lat"][:].astype(float)
dep = np.ma.filled(f["deptho"][:].astype(float), np.nan)        # (lat, lon)
NY, NX = dep.shape; CS = 0.1; LON0, LAT0 = -98.0, 24.0

def depth_at(x, y):
    i = int((x - LON0) / CS); j = int((y - LAT0) / CS)
    if 0 <= i < NX and 0 <= j < NY: return dep[j, i]
    return np.nan

def rdate(y0, y1):
    d0 = dt.date(y0, 1, 1).toordinal(); d1 = dt.date(y1, 12, 31).toordinal()
    return dt.date.fromordinal(int(rng.integers(d0, d1 + 1)))

# ---------------- natural habitat raster ----------------
hard = np.zeros((NY, NX)); coral = np.zeros((NY, NX))
def blob(arr, x, y, r_deg, peak):
    X, Y = np.meshgrid(lon, lat)
    arr[:] = np.maximum(arr, peak * np.exp(-((X - x) ** 2 + (Y - y) ** 2) / (2 * r_deg ** 2)))
for (x, y, r, p) in [(-93.60, 27.91, 0.06, 0.6), (-93.82, 27.88, 0.06, 0.6), (-94.30, 28.17, 0.04, 0.4)]:
    blob(coral, x, y, r, p)                                       # Flower Garden Banks, Stetson
X, Y = np.meshgrid(lon, lat)
fmg = (X > -84.55) & (X < -84.05) & (Y > 28.15) & (Y < 28.85)
coral[fmg] = np.maximum(coral[fmg], 0.25 * rng.random(fmg.sum()) + 0.1)  # Florida Middle Grounds
pul = (X > -83.75) & (X < -83.5) & (Y > 24.7) & (Y < 25.0)
coral[pul] = np.maximum(coral[pul], 0.15)                          # Pulley Ridge
# West Florida Shelf patchy hard bottom (20-120 m)
wfs = (X > -85.0) & (X < -82.6) & (Y > 25.5) & (Y < 29.8) & (dep > 15) & (dep < 120)
hard[wfs] = np.where(rng.random(wfs.sum()) < 0.35, rng.uniform(0.02, 0.25, wfs.sum()), 0.0)
pin = (X > -88.5) & (X < -87.4) & (Y > 29.1) & (Y < 29.6) & (dep > 50) & (dep < 130)
hard[pin] = np.maximum(hard[pin], 0.2)                             # Pinnacles trend
ms = (X > -85.85) & (X < -85.6) & (Y > 29.05) & (Y < 29.3)
hard[ms] = np.maximum(hard[ms], 0.3)                               # Madison-Swanson
banks = (X > -94.6) & (X < -91.0) & (Y > 27.7) & (Y < 28.3) & (dep > 50) & (dep < 200)
hard[banks] = np.maximum(hard[banks], np.where(rng.random(banks.sum()) < 0.15, 0.15, 0.0))  # shelf-edge banks
for a in (hard, coral):
    a[~np.isfinite(dep)] = 0.0

o = netCDF4.Dataset(os.path.join(ex, "benthic_habitat.nc"), "w")
o.title = "ILLUSTRATIVE coral cover for the SwimmingIndividuals Red Snapper example"
o.comment = "Synthetic, approximately located features; replace with a real habitat map for research use."
o.createDimension("lat", NY); o.createDimension("lon", NX)
v = o.createVariable("lat", "f4", ("lat",)); v.units = "degrees_north"; v[:] = lat
v = o.createVariable("lon", "f4", ("lon",)); v.units = "degrees_east"; v[:] = lon
for name, a in (("coral_reef", coral),):   # hard_bottom now comes from dbSEABED
    v = o.createVariable(name, "f4", ("lat", "lon"), zlib=True); v.units = "1"; v.long_name = f"fractional cover of {name}"
    v[:] = np.round(a, 3)
o.close()

# ---------------- point features ----------------
rows = []
def add(id_, typ, x, y, h, rad, cx, inst, rem, fate, rtype, rh):
    rows.append([id_, typ, round(x, 4), round(y, 4), round(h, 1), rad, cx, inst, rem, fate, rtype, rh])

# Oil & gas platforms: LA/TX shelf, denser off central Louisiana
n = 0
while n < 1400:
    x = rng.normal(-91.0, 1.6); y = rng.uniform(27.6, 29.7)
    d = depth_at(x, y)
    if not (np.isfinite(d) and 8 < d < 200) or x < -95.5 or x > -88.6: continue
    inst = rdate(1960, 2015)
    rem = ""
    u = rng.random()
    if u < 0.30 and inst.year <= 2006: rem = str(rdate(max(inst.year + 10, 1990), 2018))  # already gone before 2019
    elif u < 0.36: rem = str(rdate(2019, 2021))                              # scheduled idle-iron removals
    fate = "reefed" if (rem and rng.random() < 0.10) else "removed"
    add(f"plat_{n:04d}", "platform", x, y, d, 300, 1.0, str(inst), rem, fate, "artificial_reef",
        round(min(0.5 * d, 30.0), 1))
    n += 1

# Artificial reef permit areas (AL, MS, FL panhandle, TX nearshore)
zones = [("AL", -88.40, -87.50, 29.70, 30.20, 450), ("MS", -89.10, -88.45, 29.90, 30.20, 120),
         ("FL", -87.30, -85.60, 29.55, 30.30, 300), ("TX", -96.80, -94.30, 27.20, 29.20, 40)]
k = 0
for (st, x0, x1, y0, y1, nz) in zones:
    m = 0
    while m < nz:
        x = rng.uniform(x0, x1); y = rng.uniform(y0, y1); d = depth_at(x, y)
        if not (np.isfinite(d) and 10 < d < 60): continue
        h = float(rng.choice([2, 3, 3, 5, 8, 15]))
        add(f"ar_{st}_{k:04d}", "artificial_reef", x, y, h, 60 if h < 6 else 120, 1.0,
            str(rdate(1987, 2018)), "", "removed", "artificial_reef", "")
        m += 1; k += 1

hdr = "id,type,lon,lat,height_m,influence_radius_m,complexity,install_date,removal_date,fate,reef_type,reef_height_m"
def write(path, rws):
    with open(path, "w") as fh:
        fh.write(hdr + "\n")
        for r in rws: fh.write(",".join(str(c) for c in r) + "\n")

write(os.path.join(ex, "structures.csv"), rows)

# Scenarios: every platform still standing on 2020-01-01 in < 100 m of water is
# decommissioned during 2020 (dates spread through the year).
# The same removal date is used in both scenarios so they differ only in fate.
decom_dates = {r[0]: str(dt.date(2020, 1, 1) + dt.timedelta(days=int(rng.integers(0, 366))))
               for r in rows if r[1] == "platform" and (r[8] == "" or r[8] >= "2020-01-01") and r[4] < 100}
def decom(fate):
    out = []
    for r in rows:
        r = list(r)
        if r[0] in decom_dates:
            r[8] = decom_dates[r[0]]
            r[9] = fate
        out.append(r)
    return out

write(os.path.join(ex, "structures_decom_removal.csv"), decom("removed"))
reef = decom("reefed")
# plus new planned artificial reefs deployed off Texas & Louisiana on 2020-06-01
for i in range(60):
    while True:
        x = rng.uniform(-94.5, -90.0); y = rng.uniform(28.0, 29.3); d = depth_at(x, y)
        if np.isfinite(d) and 20 < d < 80: break
    reef.append([f"ar_new_{i:03d}", "artificial_reef", round(x, 4), round(y, 4), 8.0, 120, 1.0,
                 "2020-06-01", "", "removed", "artificial_reef", ""])
write(os.path.join(ex, "structures_decom_reefing.csv"), reef)

stand19 = sum(1 for r in rows if r[1] == "platform" and dt.date.fromisoformat(r[7]) <= dt.date(2019,1,1) and (r[8] == "" or r[8] > "2019-01-01"))
print("platforms standing 2019-01-01:", stand19, " artificial reefs:", k,
      " decommissioned in 2020 (scenarios):", sum(1 for r in decom('removed') if r[8].startswith('2020')))
