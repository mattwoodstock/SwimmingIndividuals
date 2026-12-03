#!/usr/bin/env python3
"""
Builds the data inputs of the US Caribbean (Puerto Rico / US Virgin Islands EEZ)
example from public sources:

  grid.csv              0.05 deg, 68.6-63.8 W, 14.85-21.95 N (whole US EEZ), 20 x 15 m layers
  bathymetry.nc         ETOPO 2022 15" sea-floor depth on the model grid
  benthic_habitat.nc    NOAA NCCOS benthic habitat maps of Puerto Rico, St. Thomas/
                        St. John and St. Croix (coral reef, hard bottom, rubble,
                        seagrass, mangrove, macroalgae, sand, mud) + usSEABED
                        gravel/sand/mud/rock for unmapped sea floor
  fishery_zones.nc      us_eez (usSEABED EEZ basemap), island management areas
                        (approximate), and APPROXIMATE spawning-aggregation closure
                        areas (Bajo de Sico, Abrir La Sierra, Tourmaline, Hind Bank
                        MCD, Grammanik Bank, Lang Bank)
  forcing/cefi_*.nc     NOAA CEFI MOM6 NWA12 monthly hindcast 2014-2023 to 300 m
  ocean_forcing.csv     mapping for files.csv

Usage: python3 build_inputs.py <example_dir> <cache_dir>
"""
import sys, os, glob, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "tools", "data_prep"))
import si_prep as sp

ex, cache = sys.argv[1], sys.argv[2]
os.makedirs(os.path.join(ex, "forcing"), exist_ok=True)
G = sp.Grid(lon0=-68.6, lat0=14.85, cs=0.05, nx=96, ny=142, depthmax=300, depthres=20)
G.write_csv(os.path.join(ex, "grid.csv"))

depth, ofrac = sp.etopo_bathymetry(G, sp.etopo_tiles(cache, G), os.path.join(ex, "bathymetry.nc"))
wet = np.isfinite(depth)
print("wet cells", wet.sum(), "of", wet.size)

# --- NCCOS habitat ---------------------------------------------------------------
NCCOS = "https://cdn.coastalscience.noaa.gov/datasets/e95/data/shapefiles/{}.zip"
shps = []
for k in ("p_rico", "stsj_fin", "stc_fin"):
    d = sp.unzip(sp.fetch(NCCOS.format(k), os.path.join(cache, f"nccos_{k}.zip")), os.path.join(cache, f"nccos_{k}"))
    shps.append(glob.glob(os.path.join(d, "**", "*.shp"), recursive=True)[0])

def nccos_key(r):
    t = str(r["TYPE"]).strip().lower()
    for prefix, k in [("linear reef", "coral"), ("patch reef", "coral"), ("spur and groove", "coral"),
                      ("scattered coral", "scattered"), ("colonized pavement with", "pave_sand"),
                      ("uncolonized pavement with", "pave_sand"), ("colonized", "hard"), ("uncolonized", "hard"),
                      ("reef rubble", "rubble"), ("seagrass", "seagrass"), ("macroalgae", "macroalgae"),
                      ("mangrove", "mangrove"), ("artificial", "artificial"), ("land", "land"),
                      ("sand", "sand"), ("mud", "mud")]:
        if t.startswith(prefix): return k
    return "unknown"

CLASS = {"coral": {"coral_reef": 1}, "scattered": {"coral_reef": 0.2, "hard_bottom": 0.3, "sand": 0.5},
         "pave_sand": {"hard_bottom": 0.7, "sand": 0.3}, "hard": {"hard_bottom": 1}, "rubble": {"gravel": 1},
         "seagrass": {"seagrass": 1}, "macroalgae": {"hard_bottom": 0.5, "sand": 0.5}, "mangrove": {"mangrove": 1},
         "artificial": {"artificial_reef": 1}, "land": {}, "sand": {"sand": 1}, "mud": {"mud": 1}}
cover, mapped, land = sp.polygon_cover(G, [(p, None, nccos_key) for p in shps], CLASS, sub=10)
pts = sp.load_usseabed(sp.usseabed_files(cache, ["gmx_ext", "gmx_prs"]),
                       (G.lon0 - 0.5, G.lon0 + G.nx * G.cs + 0.5, G.lat0 - 0.5, G.lat0 + G.ny * G.cs + 0.5))
print("usSEABED samples", len(pts))
sed = sp.sediments_from_usseabed(pts, G)
seafloor = np.clip(1 - land, 1e-6, 1)
final = {t: np.where(wet, (cover.get(t, 0) + (1 - mapped) * sed.get(t, 0)) / seafloor, 0.0)
         for t in sorted(set(cover) | set(sed))}
tot = sum(final.values())
print("cover sum on wet cells: mean %.3f min %.3f max %.3f" % (tot[wet].mean(), tot[wet].min(), tot[wet].max()))
for t in final: print(f"  {t:16s} mean {final[t][wet].mean():.3f}")
sp.write_habitat_nc(os.path.join(ex, "benthic_habitat.nc"), G, final, "US Caribbean benthic habitat",
                    "NOAA NCCOS Benthic Habitats of Puerto Rico and the U.S. Virgin Islands (2001; "
                    "https://products.coastalscience.noaa.gov/collections/benthic/e95usvi_pr/); USGS usSEABED (DS-146)",
                    "Fractions of the sea floor per cell. Mapped NCCOS classes take precedence (shelf to ~30 m); "
                    "deeper/unmapped sea floor uses usSEABED.")

# --- zones -------------------------------------------------------------------------
sp.fetch(sp.USSEABED["useez"], os.path.join(cache, "useez.zip")); sp.unzip(os.path.join(cache, "useez.zip"), os.path.join(cache, "useez"))
eez = sp.eez_from_usseabed_arcs(glob.glob(os.path.join(cache, "useez", "**", "useez.shp"), recursive=True)[0],
                                (G.lon0, G.lon0 + G.nx * G.cs, G.lat0, G.lat0 + G.ny * G.cs))
zones = sp.zone_masks(G, geoms={"us_eez": eez}, boxes={
    # island-based management areas (approximate; St. Thomas/St. John vs St. Croix split at 18.0 N)
    "puerto_rico":       [(-68.6, -65.25, 14.85, 21.95)],
    "st_thomas_st_john": [(-65.25, -63.8, 18.0, 21.95)],
    "st_croix":          [(-65.25, -63.8, 14.85, 18.0)],
    # APPROXIMATE seasonal spawning-aggregation closure areas
    "bajo_de_sico":      [(-67.45, -67.30, 18.20, 18.33)],
    "abrir_la_sierra":   [(-67.45, -67.36, 18.07, 18.14)],
    "tourmaline_bank":   [(-67.45, -67.35, 18.14, 18.20)],
    "hind_bank_mcd":     [(-65.00, -64.88, 18.17, 18.22)],
    "grammanik_bank":    [(-64.97, -64.93, 18.17, 18.20)],
    "lang_bank":         [(-64.48, -64.38, 17.79, 17.86)],
})
sp.write_zones_nc(os.path.join(ex, "fishery_zones.nc"), G, zones,
                  "us_eez from the usSEABED EEZ basemap (DS-146); island areas and closure areas are APPROXIMATE "
                  "coordinate boxes - replace with official CFMC / NOAA boundaries for research use.")

# --- forcing -----------------------------------------------------------------------
V = {k: sp.STD_VARS[k] for k in ("temp", "salt", "u", "v", "o2", "temp-bottom", "o2-bottom")}
w = sp.cefi_subset(os.path.join(ex, "forcing"), (G.lon0 - 0.1, G.lon0 + G.nx * G.cs + 0.1, G.lat0 - 0.1, G.lat0 + G.ny * G.cs + 0.1),
                   (2014, 2023), 300.0, V)
sp.write_forcing_csv(os.path.join(ex, "ocean_forcing.csv"), [(n, "forcing/" + f, k) for n, f, k in w],
                     extra=[("bathymetry", "bathymetry.nc", "depth", "static", 1, 0)])
print("done")
