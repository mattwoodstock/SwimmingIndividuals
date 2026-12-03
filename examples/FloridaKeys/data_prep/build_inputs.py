#!/usr/bin/env python3
"""
Builds the data inputs of the Florida Keys example from public sources:

  grid.csv                0.025 deg, 83.2-79.9 W, 24.2-25.95 N, 20 x 10 m layers
  bathymetry.nc           ETOPO 2022 15" sea-floor depth on the model grid
  benthic_habitat.nc      FWC Unified Florida Reef Tract Map v2.2 habitat classes
                          (coral reef, hard bottom, rubble->gravel, seagrass,
                          mangrove, artificial reef, sand, mud) + usSEABED
                          gravel/sand/mud/rock for unmapped sea floor
  benthic_habitat_coral_loss.nc   scenario: from 2023-09-01, half of the coral
                          reef cover becomes uncolonised hard bottom (illustrative
                          response to the 2023 marine heatwave)
  fishery_zones.nc        approximate no-take reserves (Tortugas North & South
                          Ecological Reserves incl. Riley's Hump, Dry Tortugas NP
                          Research Natural Area, Western Sambo Ecological Reserve)
  forcing/cefi_*.nc       NOAA CEFI MOM6 NWA12 monthly hindcast 1993-2023
                          (T, S, u, v, O2 to 200 m; bottom T and O2) on its own grid
  ocean_forcing.csv       mapping for files.csv

Usage: python3 build_inputs.py <example_dir> <cache_dir> <unified_reef_map.gdb>
The reef map: https://gis.myfwc.com/Data/Zips/custom/Final_UnifiedReefMap_Version2.2.zip
"""
import sys, os, numpy as np, netCDF4
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "tools", "data_prep"))
import si_prep as sp

ex, cache, gdb = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(os.path.join(ex, "forcing"), exist_ok=True)
G = sp.Grid(lon0=-83.2, lat0=24.2, cs=0.025, nx=132, ny=70, depthmax=200, depthres=20)
G.write_csv(os.path.join(ex, "grid.csv"))

# --- bathymetry -------------------------------------------------------------
depth, ofrac = sp.etopo_bathymetry(G, sp.etopo_tiles(cache, G), os.path.join(ex, "bathymetry.nc"))
wet = np.isfinite(depth)
print("wet cells", wet.sum(), "of", wet.size)

# --- habitat ------------------------------------------------------------------
CLASS = {
    ("Aggregate Reef", "Aggregate Reef"): {"coral_reef": 1},
    ("Aggregate Reef", "Spur and Groove"): {"coral_reef": 1},
    ("Individual or Aggregated Patch Reef", "Individual or Aggregated Patch Reef"): {"coral_reef": 1},
    ("Artificial", "Artificial"): {"artificial_reef": 1},
    ("Dredged/Excavated", "Dredged/Excavated"): {"sand": 1},
    ("Land", "Land"): {},
    ("Mangrove", "Mangrove"): {"mangrove": 1},
    ("Pavement", "Colonized Pavement"): {"hard_bottom": 1},
    ("Pavement", "Pavement"): {"hard_bottom": 1},
    ("Pavement", "Pavement with Sand Channels"): {"hard_bottom": 0.7, "sand": 0.3},
    ("Pavement", "Pavement with Seagrass"): {"hard_bottom": 0.5, "seagrass": 0.5},
    ("Reef Rubble", "Colonized Reef Rubble"): {"gravel": 1},
    ("Reef Rubble", "Reef Rubble"): {"gravel": 1},
    ("Reef Rubble", "Reef Rubble with Seagrass"): {"gravel": 0.5, "seagrass": 0.5},
    ("Ridge", "Ridge"): {"hard_bottom": 1},
    ("Scattered Coral/Rock in Unconsolidated Sediment", "Scattered Coral/Rock in Unconsolidated Sediment"):
        {"coral_reef": 0.2, "hard_bottom": 0.3, "sand": 0.5},
    ("Seagrass (Continuous)", "Seagrass (Continuous)"): {"seagrass": 1},
    ("Seagrass (Discontinuous)", "Seagrass (Discontinuous)"): {"seagrass": 0.5, "sand": 0.5},
    ("Unconsolidated Sediment", "Tidal Flats"): {"mud": 1},
    ("Unconsolidated Sediment", "Unconsolidated Sediment"): {"sand": 1},
}
key = lambda r: (str(r["ClassLv1"]), str(r["ClassLv2"]))
cover, mapped, land = sp.polygon_cover(G, [(gdb, "UnifiedReefMap", key)], CLASS, sub=10)
pts = sp.load_usseabed(sp.usseabed_files(cache, ["atl_ext", "atl_prs", "gmx_ext", "gmx_prs"]),
                       (G.lon0 - 0.5, G.lon0 + G.nx * G.cs + 0.5, G.lat0 - 0.5, G.lat0 + G.ny * G.cs + 0.5))
print("usSEABED samples", len(pts))
sed = sp.sediments_from_usseabed(pts, G)
seafloor = np.clip(1 - land, 1e-6, 1)
types = sorted(set(cover) | set(sed))
final = {}
for t in types:
    a = cover.get(t, 0) + (1 - mapped) * sed.get(t, 0)
    final[t] = np.where(wet, a / seafloor, 0.0)
tot = sum(final.values())
print("cover sum on wet cells: mean %.3f min %.3f max %.3f" % (tot[wet].mean(), tot[wet].min(), tot[wet].max()))
for t in types: print(f"  {t:16s} mean {final[t][wet].mean():.3f}")
src = ("FWC Unified Florida Reef Tract Map v2.2 (https://myfwc.com/research/habitat/coral/unified-reef-map/); "
       "USGS usSEABED (Data Series 118, 146)")
sp.write_habitat_nc(os.path.join(ex, "benthic_habitat.nc"), G, final, "Florida Keys benthic habitat", src,
                    "Fractions of the sea floor per cell. Mapped polygon classes take precedence; unmapped sea floor uses usSEABED.")

# scenario: coral loss after the 2023 heatwave (time-varying raster, step change)
ds = netCDF4.Dataset(os.path.join(ex, "benthic_habitat_coral_loss.nc"), "w")
ds.title = "Florida Keys benthic habitat with an illustrative 50% coral-cover loss from 2023-09-01"
ds.source = src
ds.createDimension("time", 2); ds.createDimension("lat", G.ny); ds.createDimension("lon", G.nx)
v = ds.createVariable("time", "f8", ("time",)); v.units = "days since 1993-01-01"; v.calendar = "gregorian"
v[:] = netCDF4.date2num([__import__("datetime").datetime(1993, 1, 1), __import__("datetime").datetime(2023, 9, 1)], v.units, v.calendar)
ds.createVariable("lat", "f4", ("lat",))[:] = G.lat; ds.createVariable("lon", "f4", ("lon",))[:] = G.lon
for t in types:
    v = ds.createVariable(t, "f4", ("time", "lat", "lon"), zlib=True); v.units = "1"
    a0 = final[t]
    if t == "coral_reef": a1 = 0.5 * final["coral_reef"]
    elif t == "hard_bottom": a1 = final["hard_bottom"] + 0.5 * final["coral_reef"]
    else: a1 = a0
    v[0] = np.round(a0, 4); v[1] = np.round(a1, 4)
ds.close()

# --- fishery zones (approximate boundaries) ------------------------------------
zones = sp.zone_masks(G, boxes={
    "tortugas_reserves": [(-83.10, -82.87, 24.60, 24.78),    # Tortugas North ER + DRTO Research Natural Area
                          (-83.17, -83.02, 24.30, 24.52)],   # Tortugas South ER (Riley's Hump)
    "western_sambo":     [(-81.74, -81.66, 24.46, 24.50)],
})
sp.write_zones_nc(os.path.join(ex, "fishery_zones.nc"), G, zones,
                  "APPROXIMATE no-take reserve boundaries (coordinate boxes); replace with official FKNMS/NPS boundaries for research use.")

# --- ocean forcing ---------------------------------------------------------------
V = {k: sp.STD_VARS[k] for k in ("temp", "salt", "u", "v", "o2", "temp-bottom", "o2-bottom")}
w = sp.cefi_subset(os.path.join(ex, "forcing"), (-83.35, -79.75, 24.05, 26.1), (1993, 2023), 212.5, V)
w = [(n, "forcing/" + f, k) for n, f, k in w]
sp.write_forcing_csv(os.path.join(ex, "ocean_forcing.csv"), w, extra=[("bathymetry", "bathymetry.nc", "depth", "static", 1, 0)])
print("done")
