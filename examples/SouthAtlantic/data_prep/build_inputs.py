#!/usr/bin/env python3
"""
Builds the data inputs of the US South Atlantic (North Carolina - Florida Keys)
example from public sources:

  grid.csv              0.1 deg, 81.6-74.5 W, 24.3-36.6 N, 20 x 15 m layers
  bathymetry.nc         ETOPO 2022 15" sea-floor depth on the model grid
  benthic_habitat.nc    usSEABED gravel/sand/mud and rock (hard bottom) for the region,
                        with the FWC Unified Florida Reef Tract Map where it exists
                        (SE Florida & Keys). Rock membership is sparse north of
                        Florida: SEAMAP-SA hard-bottom mapping (SCDNR) is the
                        recommended replacement for research use.
  fishery_zones.nc      APPROXIMATE South Atlantic deepwater MPAs, Oculina Bank HAPC,
                        spawning SMZs, and a hypothetical shelf bottom-closure area
  forcing/cefi_*.nc     NOAA CEFI MOM6 NWA12 monthly hindcast 2014-2023, box-averaged
                        to the model grid (3D T, u, v, O2 to 300 m; surface salinity;
                        bottom T and O2)
  ocean_forcing.csv     mapping for files.csv

Usage: python3 build_inputs.py <example_dir> <cache_dir> <unified_reef_map.gdb>
"""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "tools", "data_prep"))
import si_prep as sp

ex, cache, gdb = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(os.path.join(ex, "forcing"), exist_ok=True)
G = sp.Grid(lon0=-81.6, lat0=24.3, cs=0.1, nx=71, ny=123, depthmax=300, depthres=20)
G.write_csv(os.path.join(ex, "grid.csv"))

depth, ofrac = sp.etopo_bathymetry(G, sp.etopo_tiles(cache, G), os.path.join(ex, "bathymetry.nc"))
wet = np.isfinite(depth)
print("wet cells", wet.sum(), "of", wet.size)

# --- habitat -----------------------------------------------------------------------
URM = {  # same crosswalk as the Florida Keys example
    ("Aggregate Reef", "Aggregate Reef"): {"coral_reef": 1}, ("Aggregate Reef", "Spur and Groove"): {"coral_reef": 1},
    ("Individual or Aggregated Patch Reef", "Individual or Aggregated Patch Reef"): {"coral_reef": 1},
    ("Artificial", "Artificial"): {"artificial_reef": 1}, ("Dredged/Excavated", "Dredged/Excavated"): {"sand": 1},
    ("Land", "Land"): {}, ("Mangrove", "Mangrove"): {"mangrove": 1},
    ("Pavement", "Colonized Pavement"): {"hard_bottom": 1}, ("Pavement", "Pavement"): {"hard_bottom": 1},
    ("Pavement", "Pavement with Sand Channels"): {"hard_bottom": 0.7, "sand": 0.3},
    ("Pavement", "Pavement with Seagrass"): {"hard_bottom": 0.5, "seagrass": 0.5},
    ("Reef Rubble", "Colonized Reef Rubble"): {"gravel": 1}, ("Reef Rubble", "Reef Rubble"): {"gravel": 1},
    ("Reef Rubble", "Reef Rubble with Seagrass"): {"gravel": 0.5, "seagrass": 0.5}, ("Ridge", "Ridge"): {"hard_bottom": 1},
    ("Scattered Coral/Rock in Unconsolidated Sediment", "Scattered Coral/Rock in Unconsolidated Sediment"):
        {"coral_reef": 0.2, "hard_bottom": 0.3, "sand": 0.5},
    ("Seagrass (Continuous)", "Seagrass (Continuous)"): {"seagrass": 1},
    ("Seagrass (Discontinuous)", "Seagrass (Discontinuous)"): {"seagrass": 0.5, "sand": 0.5},
    ("Unconsolidated Sediment", "Tidal Flats"): {"mud": 1}, ("Unconsolidated Sediment", "Unconsolidated Sediment"): {"sand": 1},
}
cover, mapped, land = sp.polygon_cover(G, [(gdb, "UnifiedReefMap", lambda r: (str(r["ClassLv1"]), str(r["ClassLv2"])))], URM, sub=6)
pts = sp.load_usseabed(sp.usseabed_files(cache, ["atl_ext", "atl_prs", "gmx_ext", "gmx_prs"]),
                       (G.lon0 - 0.5, G.lon0 + G.nx * G.cs + 0.5, G.lat0 - 0.5, G.lat0 + G.ny * G.cs + 0.5))
print("usSEABED samples", len(pts))
sed = sp.sediments_from_usseabed(pts, G)
seafloor = np.clip(1 - land, 1e-6, 1)
final = {t: np.where(wet, (cover.get(t, 0) + (1 - mapped) * sed.get(t, 0)) / seafloor, 0.0)
         for t in sorted(set(cover) | set(sed))}
tot = sum(final.values())
print("cover sum on wet cells: mean %.3f min %.3f max %.3f" % (tot[wet].mean(), tot[wet].min(), tot[wet].max()))
for t in final: print(f"  {t:16s} mean {final[t][wet].mean():.3f}")
sp.write_habitat_nc(os.path.join(ex, "benthic_habitat.nc"), G, final, "US South Atlantic benthic habitat",
                    "USGS usSEABED (DS-118, DS-146); FWC Unified Florida Reef Tract Map v2.2",
                    "Fractions of the sea floor per cell. hard_bottom from usSEABED rock membership is sparse north of "
                    "Florida; replace with SEAMAP-SA hard-bottom mapping for research use.")

# --- zones (APPROXIMATE boxes) ---------------------------------------------------------
zones = sp.zone_masks(G, boxes={
    "deepwater_mpas": [(-77.10, -76.90, 33.20, 33.40),   # Snowy Grouper Wreck
                       (-78.25, -78.05, 32.85, 33.05),   # Northern South Carolina
                       (-79.15, -78.95, 32.25, 32.45),   # Edisto
                       (-79.25, -79.10, 32.05, 32.15),   # Charleston Deep Artificial Reef
                       (-79.35, -79.15, 31.35, 31.55),   # Georgia
                       (-80.25, -80.05, 30.35, 30.55),   # North Florida
                       (-80.05, -79.95, 27.00, 27.10),   # St. Lucie Hump
                       (-80.40, -80.20, 24.55, 24.70)],  # East Hump
    "oculina_hapc":   [(-80.05, -79.85, 27.50, 28.50)],
    "spawning_smzs":  [(-78.45, -78.35, 32.95, 33.05),   # Devil's Hole / Georgetown Hole
                       (-78.62, -78.52, 32.50, 32.60),   # Area 51
                       (-78.64, -78.54, 32.36, 32.46)],  # Area 53
    "shelf_bottom_closure": [(-81.0, -79.8, 29.5, 31.5)],  # hypothetical NE Florida / Georgia closure
})
sp.write_zones_nc(os.path.join(ex, "fishery_zones.nc"), G, zones,
                  "APPROXIMATE boxes for South Atlantic MPAs / HAPC / SMZs and a hypothetical closure; replace with "
                  "official SAFMC / NOAA boundaries for research use.")

# --- forcing (box-averaged to the model grid to keep the bundle small) ---------------------
V = {k: sp.STD_VARS[k] for k in ("temp", "u", "v", "o2", "salt-surf", "temp-bottom", "o2-bottom")}
w = sp.cefi_subset(os.path.join(ex, "forcing"), (G.lon0 - 0.2, G.lon0 + G.nx * G.cs + 0.2, G.lat0 - 0.2, G.lat0 + G.ny * G.cs + 0.2),
                   (2014, 2023), 300.0, V, bin_to=G)
sp.write_forcing_csv(os.path.join(ex, "ocean_forcing.csv"), [(n, "forcing/" + f, k) for n, f, k in w],
                     extra=[("bathymetry", "bathymetry.nc", "depth", "static", 1, 0)])
print("done")
