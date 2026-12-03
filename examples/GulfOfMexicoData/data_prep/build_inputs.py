#!/usr/bin/env python3
"""
Shared Gulf of America/Mexico inputs for the Mackerel, DVM and Diver examples
(their common grid: 98-80.5 W, 23.92-31 N, 0.1336 deg):

  bathymetry.nc               ETOPO 2022 15" sea-floor depth on the grid
  benthic_habitat.nc          dbSEABED gravel / sand / mud / hard_bottom cover
  forcing/cefi_temp-surf.nc   NOAA CEFI MOM6 monthly SST, 1993-2023
  forcing/cefi_salt-surf.nc   NOAA CEFI MOM6 monthly SSS, 1993-2023
  forcing/cefi_temp.nc        3D temperature to 1000 m, 2019 (DVM / Diver)
  forcing/cefi_o2.nc          3D dissolved O2 (mg L-1) to 1000 m, 2019 (DVM / Diver)

Usage: python3 build_inputs.py <GulfOfMexicoData_dir> <cache_dir>
"""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "tools", "data_prep"))
import si_prep as sp
out, cache = sys.argv[1], sys.argv[2]
os.makedirs(os.path.join(out, "forcing"), exist_ok=True)
cs = 0.133587793
G = sp.Grid(lon0=-98.0, lat0=31.0 - 53 * cs, cs=cs, nx=131, ny=53, depthmax=1000, depthres=1)
depth, _ = sp.etopo_bathymetry(G, sp.etopo_tiles(cache, G), os.path.join(out, "bathymetry.nc"))
wet = np.isfinite(depth); print("wet cells", wet.sum(), "of", wet.size)
hab = sp.dbseabed_layers(G, cache)
hab = {k: np.where(wet, v, 0.0) for k, v in hab.items()}
for k, v in hab.items(): print(f"  {k:12s} mean {v[wet].mean():.3f}")
sp.write_habitat_nc(os.path.join(out, "benthic_habitat.nc"), G, hab, "Gulf of Mexico seabed habitat (dbSEABED)",
                    "dbSEABED gridded surficial sediments (C. Jenkins, INSTAAR; via CSDMS)",
                    "gravel+sand+mud = (1 - rock) x re-closed shares; hard_bottom = exposed rock fraction")
bbox = (-98.6, -80.3, 23.7, 31.2)
sp.cefi_subset(os.path.join(out, "forcing"), bbox, (1993, 2023), 5.0,
               {k: sp.STD_VARS[k] for k in ("temp-surf", "salt-surf")})
sp.cefi_subset(os.path.join(out, "forcing"), bbox, (2019, 2019), 1000.0,
               {k: sp.STD_VARS[k] for k in ("temp", "o2")})
print("done")
