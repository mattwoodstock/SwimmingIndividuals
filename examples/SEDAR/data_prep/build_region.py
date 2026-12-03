#!/usr/bin/env python3
"""
Builds the shared regional inputs of the SEDAR stock examples
(examples/SEDAR/<Region>/data/) from public sources.

Regions (0.1 degree grids, 30 x 20 m layers to 600 m):
  GulfOfMexico   98.0-80.4 W, 23.5-30.9 N   US Gulf (GMFMC) and the Florida Straits
  SouthAtlantic  81.6-74.5 W, 24.3-36.6 N   North Carolina to the Florida Keys (SAFMC)
  Caribbean      75.0-58.0 W, 10.0-22.0 N   Eastern Caribbean: Hispaniola / Mona Passage to
                                             the Lesser Antilles, so that the US Caribbean
                                             (PR/USVI) is embedded in its upstream larval
                                             sources (CFMC stocks)

Outputs per region:
  grid.csv, bathymetry.nc   ETOPO 2022 15" sea-floor depth
  benthic_habitat.nc        fractions of sea floor per cell:
      Gulf:      dbSEABED gravel/sand/mud/rock; UNEP-WCMC coral reefs; FWC Unified
                 Reef Map (Keys)
      S Atl.:    usSEABED gravel/sand/mud/rock; UNEP-WCMC coral reefs; FWC Unified Reef Map
      Caribbean: NOAA NCCOS PR/USVI habitat maps; usSEABED near PR/USVI; UNEP-WCMC coral
                 reefs elsewhere; outside mapped areas a bathymetry PROXY (rugged shelf ->
                 hard bottom; remaining shelf sand; deeper mud)
  structures.csv            (Gulf) oil & gas platforms + artificial reefs (SYNTHETIC positions;
                            kept as is, replace with BOEM data)
  fishery_zones.nc          us_eez + APPROXIMATE management / closure areas
  forcing/cefi_*.nc         NOAA CEFI MOM6 NWA12 monthly hindcast 2014-2023 (built separately
                            by tools/data_prep/build_forcing.py from forcing_spec.csv)
  ocean_forcing.csv         variable -> file mapping (paths relative to the data directory)

Usage:
  python3 examples/SEDAR/data_prep/build_region.py <Region> <cache_dir> [--fwc-gdb PATH] [--skip-forcing]
"""
import sys, os, glob, csv, shutil, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "data_prep"))
import si_prep as sp

REGIONS = {
    "GulfOfMexico":  dict(grid=(-98.0, 23.5, 0.1, 176, 74), usseabed=["gmx_ext", "gmx_prs"]),
    "SouthAtlantic": dict(grid=(-81.6, 24.3, 0.1, 71, 123), usseabed=["atl_ext", "atl_prs", "gmx_ext", "gmx_prs"]),
    "Caribbean":     dict(grid=(-75.0, 10.0, 0.1, 170, 120), usseabed=["gmx_ext", "gmx_prs"]),
}
FORCING_VARS = "temp;u;v;o2;salt-surf;temp-bottom;o2-bottom"
YEARS = (2014, 2023)
WCMC_URL = "https://datadownload-production.s3.amazonaws.com/WCMC008_CoralReefs2021_v4_1.zip"
NCCOS = "https://cdn.coastalscience.noaa.gov/datasets/e95/data/shapefiles/{}.zip"
FWC_URM = {  # FWC Unified Florida Reef Tract Map crosswalk (same as the Florida Keys example)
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
NCCOS_CLASS = {"coral": {"coral_reef": 1}, "scattered": {"coral_reef": 0.2, "hard_bottom": 0.3, "sand": 0.5},
               "pave_sand": {"hard_bottom": 0.7, "sand": 0.3}, "hard": {"hard_bottom": 1}, "rubble": {"gravel": 1},
               "seagrass": {"seagrass": 1}, "macroalgae": {"hard_bottom": 0.5, "sand": 0.5}, "mangrove": {"mangrove": 1},
               "artificial": {"artificial_reef": 1}, "land": {}, "sand": {"sand": 1}, "mud": {"mud": 1}}

# APPROXIMATE management / closure areas (lon0, lon1, lat0, lat1). Replace with official
# council / NOAA boundaries for research use.
ZONES = {
    "GulfOfMexico": {
        "madison_swanson":     [(-85.84, -85.63, 29.10, 29.29)],
        "steamboat_lumps":     [(-84.80, -84.62, 28.05, 28.23)],
        "the_edge":            [(-85.27, -85.07, 28.43, 28.85)],
        "pulley_ridge_hapc":   [(-83.90, -83.45, 24.80, 26.30)],
        "flower_garden_banks": [(-93.90, -93.55, 27.80, 27.95), (-93.10, -92.95, 27.85, 27.95)],
        "tortugas_reserves":   [(-83.15, -82.80, 24.58, 24.75), (-83.10, -82.90, 24.30, 24.45)],
        "west_florida_shelf":  [(-85.5, -80.4, 23.5, 30.9)],
        "western_gulf":        [(-98.0, -89.0, 23.5, 30.9)],
    },
    "SouthAtlantic": {
        "deepwater_mpas": [(-77.10, -76.90, 33.20, 33.40), (-78.25, -78.05, 32.85, 33.05), (-79.15, -78.95, 32.25, 32.45),
                           (-79.25, -79.10, 32.05, 32.15), (-79.35, -79.15, 31.35, 31.55), (-80.25, -80.05, 30.35, 30.55),
                           (-80.05, -79.95, 27.00, 27.10), (-80.40, -80.20, 24.55, 24.70)],
        "oculina_hapc":   [(-80.05, -79.85, 27.50, 28.50)],
        "spawning_smzs":  [(-78.45, -78.35, 32.95, 33.05), (-78.62, -78.52, 32.50, 32.60), (-78.64, -78.54, 32.36, 32.46)],
        "florida_keys":   [(-81.6, -80.0, 24.3, 25.4)],
        "north_of_hatteras_line": [(-76.0, -74.5, 35.2, 36.6)],
    },
    "Caribbean": {
        "puerto_rico":       [(-68.6, -65.25, 14.85, 21.95)],
        "st_thomas_st_john": [(-65.25, -63.8, 18.0, 21.95)],
        "st_croix":          [(-65.25, -63.8, 14.85, 18.0)],
        "bajo_de_sico":      [(-67.45, -67.30, 18.20, 18.33)],
        "abrir_la_sierra":   [(-67.45, -67.36, 18.07, 18.14)],
        "tourmaline_bank":   [(-67.45, -67.35, 18.14, 18.20)],
        "hind_bank_mcd":     [(-65.00, -64.88, 18.17, 18.22)],
        "grammanik_bank":    [(-64.97, -64.93, 18.17, 18.20)],
        "lang_bank":         [(-64.48, -64.38, 17.79, 17.86)],
    },
}

def wcmc_cover(G, cache):
    """Fraction of each cell inside UNEP-WCMC coral reef polygons (and around reef points)."""
    import pyogrio, shapely
    d = sp.unzip(sp.fetch(WCMC_URL, os.path.join(cache, "WCMC008.zip")), os.path.join(cache, "wcmc008"))
    bbox = (G.lon0, G.lat0, G.lon0 + G.nx * G.cs, G.lat0 + G.ny * G.cs)
    sub = 10
    xs = G.lon0 + (np.arange(G.nx * sub) + 0.5) * G.cs / sub; ys = G.lat0 + (np.arange(G.ny * sub) + 0.5) * G.cs / sub
    PX, PY = np.meshgrid(xs, ys); hit = np.zeros(PX.shape, bool)
    for shp in glob.glob(os.path.join(d, "**", "*.shp"), recursive=True):
        meta, _f, geom, _fl = pyogrio.raw.read(shp, bbox=bbox)
        if geom is None or len(geom) == 0: continue
        gs = shapely.from_wkb(geom, on_invalid="fix")
        if "Py" in shp or "point" in shp.lower():           # reef points: ~1 km disc
            gs = shapely.buffer(gs, 0.01)
        tree = shapely.STRtree(gs)
        pi, _gi = tree.query(shapely.points(PX.ravel(), PY.ravel()), predicate="within")
        hit.ravel()[pi] = True
    return hit.reshape(G.ny, sub, G.nx, sub).mean(axis=(1, 3))

def rugosity(G, tiles):
    """Standard deviation (m) of 15" elevation within each cell (ocean pixels)."""
    s1 = np.zeros((G.ny, G.nx)); s2 = np.zeros_like(s1); n = np.zeros_like(s1)
    for tp in tiles:
        a, lon, lat = sp._read_tif(tp)
        ix = np.floor((lon - G.lon0) / G.cs).astype(int); iy = np.floor((lat - G.lat0) / G.cs).astype(int)
        cols = np.where((ix >= 0) & (ix < G.nx))[0]; rows = np.where((iy >= 0) & (iy < G.ny))[0]
        if len(cols) == 0 or len(rows) == 0: continue
        sub = a[np.ix_(rows, cols)].astype(np.float64); oc = sub < 0
        I = np.broadcast_to(ix[cols], sub.shape); J = np.broadcast_to(iy[rows][:, None], sub.shape)
        np.add.at(n, (J, I), oc); np.add.at(s1, (J, I), np.where(oc, sub, 0)); np.add.at(s2, (J, I), np.where(oc, sub ** 2, 0))
    m = s1 / np.maximum(n, 1)
    return np.sqrt(np.maximum(s2 / np.maximum(n, 1) - m ** 2, 0))

def depth_proxy(depth, rug):
    """Unmapped sea floor: rugged shelf/slope -> hard bottom; else sand (<100 m) or mud."""
    hb = np.where(depth < 250, np.clip((rug - 4.0) / 40.0, 0, 0.6), 0.0)
    sand = np.where(depth < 100, 1 - hb, 0.3 * (1 - hb)); mud = 1 - hb - sand
    return {"hard_bottom": hb, "sand": sand, "mud": mud, "gravel": np.zeros_like(hb)}

def main():
    region, cache = sys.argv[1], sys.argv[2]
    gdb = sys.argv[sys.argv.index("--fwc-gdb") + 1] if "--fwc-gdb" in sys.argv else None
    R = REGIONS[region]; out = os.path.join(ROOT, "examples", "SEDAR", region, "data")
    os.makedirs(os.path.join(out, "forcing"), exist_ok=True); os.makedirs(cache, exist_ok=True)
    lon0, lat0, cs, nx, ny = R["grid"]
    G = sp.Grid(lon0=lon0, lat0=lat0, cs=cs, nx=nx, ny=ny, depthmax=600, depthres=30)
    G.write_csv(os.path.join(out, "grid.csv"))
    tiles = sp.etopo_tiles(cache, G)
    depth, ofrac = sp.etopo_bathymetry(G, tiles, os.path.join(out, "bathymetry.nc"))
    wet = np.isfinite(depth); dfill = np.nan_to_num(depth, nan=0.0)
    print(region, "wet cells", wet.sum(), "of", wet.size, flush=True)

    # ---------------- sediments (base layer)
    ext = (G.lon0 - 0.5, G.lon0 + G.nx * G.cs + 0.5, G.lat0 - 0.5, G.lat0 + G.ny * G.cs + 0.5)
    if region == "GulfOfMexico":
        sed = sp.dbseabed_layers(G, cache)
        tot = sum(sed.values()); prox = depth_proxy(dfill, rugosity(G, tiles))
        sed = {k: np.where(tot > 0.5, sed.get(k, 0), prox[k]) for k in prox}
        src = "dbSEABED Gulf of Mexico grids (C. Jenkins, INSTAAR; via CSDMS)"
    else:
        pts = sp.load_usseabed(sp.usseabed_files(cache, R["usseabed"]), ext)
        print("usSEABED samples", len(pts), flush=True)
        sed = sp.sediments_from_usseabed(pts, G)
        src = "USGS usSEABED (DS-118, DS-146)"
        if region == "Caribbean":     # usSEABED only near samples; bathymetry proxy elsewhere
            from scipy.spatial import cKDTree
            near = cKDTree(pts[:, [1, 0]]).query(np.c_[np.meshgrid(G.lon, G.lat)[0].ravel(),
                                                       np.meshgrid(G.lon, G.lat)[1].ravel()])[0].reshape(G.ny, G.nx) < 0.3
            prox = depth_proxy(dfill, rugosity(G, tiles))
            sed = {k: np.where(near, sed.get(k, 0), prox[k]) for k in prox}
            src += "; bathymetry-derived proxy (ETOPO 2022 rugosity) away from samples"

    # ---------------- mapped habitat polygons (take precedence where present)
    layers, cmap = [], {}
    if gdb and region in ("GulfOfMexico", "SouthAtlantic"):
        layers.append((gdb, "UnifiedReefMap", lambda r: (str(r["ClassLv1"]), str(r["ClassLv2"])))); cmap.update(FWC_URM)
        src += "; FWC Unified Florida Reef Tract Map v2.2"
    if region == "Caribbean":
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
        for k in ("p_rico", "stsj_fin", "stc_fin"):
            d = sp.unzip(sp.fetch(NCCOS.format(k), os.path.join(cache, f"nccos_{k}.zip")), os.path.join(cache, f"nccos_{k}"))
            layers.append((glob.glob(os.path.join(d, "**", "*.shp"), recursive=True)[0], None, nccos_key))
        cmap.update(NCCOS_CLASS)
        src += "; NOAA NCCOS benthic habitats of Puerto Rico and the USVI"
    if layers:
        cover, mapped, land = sp.polygon_cover(G, layers, cmap, sub=6)
    else:
        cover, mapped, land = {}, np.zeros((G.ny, G.nx)), np.zeros((G.ny, G.nx))
    seafloor = np.clip(1 - land, 1e-6, 1)
    final = {t: np.where(wet, (cover.get(t, 0) + (1 - mapped) * sed.get(t, 0)) / seafloor, 0.0)
             for t in sorted(set(cover) | set(sed))}

    # ---------------- coral reefs elsewhere (UNEP-WCMC), replacing sediment share
    reef = np.where(wet, wcmc_cover(G, cache), 0.0) * (1 - mapped)
    final.setdefault("coral_reef", np.zeros((G.ny, G.nx)))
    for t in final:
        if t != "coral_reef": final[t] = final[t] * (1 - reef)
    final["coral_reef"] = final["coral_reef"] + reef
    src += "; UNEP-WCMC Global Distribution of Coral Reefs v4.1 (2021)"
    tot = sum(final.values())
    print("cover sum on wet cells: mean %.3f min %.3f max %.3f" % (tot[wet].mean(), tot[wet].min(), tot[wet].max()))
    for t in final: print(f"  {t:16s} mean {final[t][wet].mean():.4f}")
    sp.write_habitat_nc(os.path.join(out, "benthic_habitat.nc"), G, final, f"SEDAR {region} benthic habitat", src,
                        "Fractions of the sea floor per cell. Polygon maps take precedence; coral reef cover from "
                        "UNEP-WCMC replaces sediment elsewhere. Bathymetry-proxy cells are approximate.")

    # ---------------- structures (Gulf: platforms / artificial reefs)
    if region == "GulfOfMexico":
        if not os.path.isfile(os.path.join(out, "structures.csv")):
            print("WARNING: no structures.csv in", out, "- add platforms / artificial reefs (e.g. import_boem_platforms)")

    # ---------------- zones
    sp.fetch(sp.USSEABED["useez"], os.path.join(cache, "useez.zip")); sp.unzip(os.path.join(cache, "useez.zip"), os.path.join(cache, "useez"))
    eez = sp.eez_from_usseabed_arcs(glob.glob(os.path.join(cache, "useez", "**", "useez.shp"), recursive=True)[0],
                                    (G.lon0, G.lon0 + G.nx * G.cs, G.lat0, G.lat0 + G.ny * G.cs))
    zones = sp.zone_masks(G, geoms={"us_eez": eez} if eez is not None else {}, boxes=ZONES[region])
    if "us_eez" in zones:
        print("us_eez cells", int((zones["us_eez"] > 0.5).sum()))
    sp.write_zones_nc(os.path.join(out, "fishery_zones.nc"), G, zones,
                      "us_eez from the usSEABED EEZ basemap; all other areas are APPROXIMATE coordinate boxes - "
                      "replace with official council / NOAA boundaries for research use.")

    # ---------------- forcing spec + mapping (the NetCDF files are built/downloaded on demand)
    with open(os.path.join(out, "forcing_spec.csv"), "w") as f:
        f.write("variables,bbox,years,zmax,bin_to_grid\n")
        f.write(f"{FORCING_VARS},{G.lon0 - 0.2:.2f};{G.lon0 + G.nx * G.cs + 0.2:.2f};{G.lat0 - 0.2:.2f};"
                f"{G.lat0 + G.ny * G.cs + 0.2:.2f},{YEARS[0]};{YEARS[1]},600,1\n")
    names = FORCING_VARS.split(";")
    kinds = {n: ("3d" if sp.STD_VARS[n][1] == "3d" else "2d") for n in names}
    sp.write_forcing_csv(os.path.join(out, "ocean_forcing.csv"), [(n, f"../data/forcing/cefi_{n}.nc", kinds[n]) for n in names],
                         extra=[("bathymetry", "../data/bathymetry.nc", "depth", "static", 1, 0)])
    if "--skip-forcing" not in sys.argv:
        import build_forcing
        build_forcing.main(out, cache)
    print("done", region)

if __name__ == "__main__":
    main()
