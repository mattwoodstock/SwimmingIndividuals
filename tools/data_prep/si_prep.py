#!/usr/bin/env python3
"""
SwimmingIndividuals data-preparation toolkit (used by examples/*/data_prep).

Builds model inputs from public data so example inputs are reproducible:

  cefi_subset(...)      NOAA CEFI regional MOM6 hindcast (AWS Open Data) read by
                        byte ranges through the kerchunk references, subset to a
                        region / depth / years, written on the SOURCE grid (the
                        model regrids at load) as int16-packed, zlib-compressed,
                        one-record-per-chunk NetCDF (fast, low-memory reads).
  etopo_bathymetry(...) ETOPO 2022 15 arc-second tiles -> model-grid depth (m,
                        positive) with an ocean-fraction land mask.
  habitat_raster(...)   Polygon habitat maps (FWC Unified Florida Reef Tract Map,
                        NOAA NCCOS PR/USVI maps, ...) rasterised to fractional
                        cover by sub-cell sampling, with unmapped sea floor filled
                        from usSEABED gravel/sand/mud/rock point data (inverse-
                        distance weighting).
  zone_masks(...)       Named 0/1 masks from polygons (e.g. the US EEZ) or boxes.

Requirements: numpy, netCDF4, requests, tifffile, pyogrio, shapely, pyproj.
All grids follow grid.csv conventions: cell (i, j) spans
lon0 + (i-1)*cs .. lon0 + i*cs and lat0 + (j-1)*cs .. lat0 + j*cs, j = 1 south.
"""
import json, zlib, base64, itertools, functools, datetime, csv, math, os
import numpy as np
import netCDF4

def fetch(url, dest):
    """Download `url` to `dest` once (cached)."""
    if not os.path.exists(dest):
        os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
        import requests
        with requests.get(url, stream=True, timeout=1800) as r:
            r.raise_for_status()
            with open(dest + ".part", "wb") as f:
                for chunk in r.iter_content(1 << 20): f.write(chunk)
        os.replace(dest + ".part", dest)
    return dest

def unzip(path, dest):
    import zipfile
    if not os.path.isdir(dest):
        zipfile.ZipFile(path).extractall(dest)
    return dest

ETOPO_15S = "https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/data/15s/15s_surface_elev_gtif/ETOPO_2022_v1_15s_{}_surface.tif"
USSEABED = {"atl_ext": "https://pubs.usgs.gov/ds/2005/118/data/atl_ext.zip",
            "atl_prs": "https://pubs.usgs.gov/ds/2005/118/data/atl_prs.zip",
            "gmx_ext": "https://pubs.usgs.gov/ds/2006/146/data/gmx_ext.zip",
            "gmx_prs": "https://pubs.usgs.gov/ds/2006/146/data/gmx_prs.zip",
            "useez":   "https://pubs.usgs.gov/ds/2006/146/basemaps/useez/useez.zip"}

def usseabed_files(cache, sets):
    """Download + unzip usSEABED sets (e.g. ['atl_ext','atl_prs']); return the .TXT paths."""
    import glob
    out = []
    for k in sets:
        d = unzip(fetch(USSEABED[k], os.path.join(cache, k + ".zip")), os.path.join(cache, k))
        out += glob.glob(os.path.join(d, "**", "*.TXT"), recursive=True) + glob.glob(os.path.join(d, "**", "*.txt"), recursive=True)
    return [p for p in out if not p.lower().endswith("meta.txt")]

def etopo_tiles(cache, grid):
    """Download the ETOPO 2022 15s tiles covering the grid. Tiles are 15 x 15 deg and
    are named by their NORTH-WEST corner (N30W090 spans 15-30 N, 90-75 W)."""
    lat1 = grid.lat0 + grid.ny * grid.cs; lon1 = grid.lon0 + grid.nx * grid.cs
    tops = sorted({int(np.floor(y / 15) * 15 + 15) for y in np.arange(grid.lat0, lat1, 1.0).tolist() + [lat1 - 1e-6]})
    wests = sorted({int(np.floor(x / 15) * 15) for x in np.arange(grid.lon0, lon1, 1.0).tolist() + [lon1 - 1e-6]})
    tiles = []
    for la in tops:
        for lo in wests:
            name = f"{'N' if la >= 0 else 'S'}{abs(la):02d}{'W' if lo < 0 else 'E'}{abs(lo):03d}"
            tiles.append(fetch(ETOPO_15S.format(name), os.path.join(cache, f"etopo15s_{name}.tif")))
    return tiles

# ----------------------------------------------------------------------------
# Model grid
# ----------------------------------------------------------------------------
class Grid:
    def __init__(self, lon0, lat0, cs, nx, ny, depthmax, depthres):
        self.lon0, self.lat0, self.cs, self.nx, self.ny = lon0, lat0, cs, nx, ny
        self.depthmax, self.depthres = depthmax, depthres
    @property
    def lon(self): return self.lon0 + (np.arange(self.nx) + 0.5) * self.cs
    @property
    def lat(self): return self.lat0 + (np.arange(self.ny) + 0.5) * self.cs
    def write_csv(self, path):
        rows = [("depthmax", self.depthmax, "Maximum modeled depth (m; positive)"),
                ("latres", self.ny, "Number of latitude grid cells"),
                ("lonres", self.nx, "Number of longitude grid cells"),
                ("depthres", self.depthres, f"Number of depth layers ({self.depthmax / self.depthres:g} m each)"),
                ("cellsize", self.cs, "Cell size (degrees)"),
                ("xurcorner", round(self.lon0 + self.nx * self.cs, 6), "Eastern (maximum) longitude"),
                ("xllcorner", self.lon0, "Western (minimum) longitude"),
                ("yulcorner", round(self.lat0 + self.ny * self.cs, 6), "Northern (maximum) latitude"),
                ("yllcorner", self.lat0, "Southern (minimum) latitude")]
        with open(path, "w") as f:
            f.write("Name,Value,Description\n")
            for r in rows: f.write(f"{r[0]},{r[1]},{r[2]}\n")

# ----------------------------------------------------------------------------
# CEFI MOM6 via kerchunk references
# ----------------------------------------------------------------------------
CEFI = "https://noaa-oar-cefi-regional-mom6-pds.s3.amazonaws.com"
O2_TO_MGL = 1.025 * 32000.0   # mol kg-1 -> mg L-1

def _s3url(u):
    if u.startswith("s3://"):
        b, k = u[5:].split("/", 1)
        return f"https://{b}.s3.amazonaws.com/{k}"
    return u

_SESSION = None
def _get(url, rng=None):
    import requests
    global _SESSION
    _SESSION = _SESSION or requests.Session()
    h = {"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {}
    for a in range(6):
        try:
            r = _SESSION.get(url, headers=h, timeout=300); r.raise_for_status(); return r.content
        except Exception:
            if a == 5: raise

@functools.lru_cache(None)
def _refs(json_url):
    return json.loads(_get(json_url))["refs"]

def _decode(meta, raw):
    for f in reversed(meta["filters"] or []):
        if f["id"] == "zlib": raw = zlib.decompress(raw)
        elif f["id"] == "shuffle":
            es = f["elementsize"]; raw = np.frombuffer(raw, np.uint8).reshape(es, -1).T.copy().tobytes()
        else: raise ValueError(f)
    if meta.get("compressor"): raise ValueError(meta["compressor"])
    return np.frombuffer(raw, np.dtype(meta["dtype"]))

def _read(json_url, name, sl):
    r = _refs(json_url); meta = json.loads(r[f"{name}/.zarray"])
    shape, cs = meta["shape"], meta["chunks"]
    sl = [s if s is not None else slice(0, n) for s, n in zip(sl, shape)]
    out = np.empty([s.stop - s.start for s in sl], np.dtype(meta["dtype"]))
    for idx in itertools.product(*[range(s.start // c, (s.stop - 1) // c + 1) for s, c in zip(sl, cs)]):
        ref = r.get(f"{name}/" + ".".join(map(str, idx)))
        if ref is None:
            c = np.full(cs, np.nan, np.dtype(meta["dtype"]))
        else:
            raw = (base64.b64decode(ref[7:]) if ref.startswith("base64:") else ref.encode()) if isinstance(ref, str) \
                  else _get(_s3url(ref[0]), (ref[1], ref[1] + ref[2] - 1))
            c = _decode(meta, raw).reshape(cs)
        src, dst = [], []
        for i, s, cl in zip(idx, sl, cs):
            a, b = max(s.start, i * cl), min(s.stop, (i + 1) * cl)
            src.append(slice(a - i * cl, b - i * cl)); dst.append(slice(a - s.start, b - s.start))
        out[tuple(dst)] = c[tuple(src)]
    return out

def cefi_json(var, freq="monthly", release="r20250715", region="northwest_atlantic"):
    tag = {"r20250715": "199301-202312", "r20230520": "199301-201912"}[release]
    return (f"{CEFI}/{region}/full_domain/hindcast/{freq}/regrid/{release}/"
            f"{var}.nwa.full.hcast.{freq}.regrid.{release}.{tag}.json")

def _binavg(field, slon, slat, grid):
    ix = np.floor((slon - grid.lon0) / grid.cs).astype(int); iy = np.floor((slat - grid.lat0) / grid.cs).astype(int)
    lead = field.shape[:-2]; acc = np.zeros(lead + (grid.ny, grid.nx)); cnt = np.zeros_like(acc)
    for j, yy in enumerate(iy):
        if not 0 <= yy < grid.ny: continue
        for i, xx in enumerate(ix):
            if not 0 <= xx < grid.nx: continue
            v = field[..., j, i]; ok = np.isfinite(v)
            acc[..., yy, xx] += np.where(ok, v, 0); cnt[..., yy, xx] += ok
    with np.errstate(invalid="ignore"):
        return np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)

def cefi_subset(out_dir, bbox, years, zmax, variables, release="r20250715", prefix="cefi", bin_to=None):
    """
    variables: dict canonical_name -> (cefi_var, kind '3d'|'2d', scale, (lo, hi) packing range, units)
    Writes one NetCDF per variable: <out_dir>/<prefix>_<name>.nc on the source 1/12 deg grid.
    Returns list of (name, filename, kind).
    """
    lon0, lon1, lat0, lat1 = bbox
    first = cefi_json(next(iter(variables.values()))[0], release=release)
    lat = _read(first, "lat", [None]); lon = _read(first, "lon", [None])
    t = _read(first, "time", [None])
    v3 = [v[0] for v in variables.values() if v[1] == "3d"]
    z = _read(cefi_json(v3[0], release=release), "z_l", [None]) if v3 else np.array([0.0])
    dates = [datetime.date(1993, 1, 1) + datetime.timedelta(days=float(x)) for x in t]
    it = [k for k, d in enumerate(dates) if years[0] <= d.year <= years[1]]
    ts = slice(it[0], it[-1] + 1)
    xs = slice(max(0, int(np.searchsorted(lon, lon0)) - 1), min(len(lon), int(np.searchsorted(lon, lon1)) + 1))
    ys = slice(max(0, int(np.searchsorted(lat, lat0)) - 1), min(len(lat), int(np.searchsorted(lat, lat1)) + 1))
    zs = slice(0, int(np.searchsorted(z, zmax)) + 1)
    written = []
    for name, (var, kind, scale, (lo, hi), units) in variables.items():
        url = cefi_json(var, release=release)
        fn = f"{prefix}_{name}.nc"
        if os.path.exists(os.path.join(out_dir, fn)):           # already built: keep (cache)
            written.append((name, fn, kind)); continue
        print(f"  CEFI {var}: {len(it)} records", flush=True)
        sl = [ts, zs, ys, xs] if kind == "3d" else [ts, ys, xs]
        A = _read(url, var, sl).astype(np.float64) * scale
        olat, olon = lat[ys], lon[xs]
        if bin_to is not None:                       # box-average onto the model grid (smaller files)
            A = _binavg(A, olon, olat, bin_to); olat, olon = bin_to.lat, bin_to.lon
        fn = f"{prefix}_{name}.nc"
        ds = netCDF4.Dataset(os.path.join(out_dir, fn), "w")
        ds.title = f"NOAA CEFI NWA12 MOM6-COBALT hindcast {release}: {var} ({years[0]}-{years[1]} monthly)"
        ds.source = url
        ds.references = "Ross et al. 2023, GMD 16:6943, doi:10.5194/gmd-16-6943-2023; data doi:10.5281/zenodo.7893386"
        ds.createDimension("time", None); ds.createDimension("lat", len(olat)); ds.createDimension("lon", len(olon))
        v = ds.createVariable("time", "f8", ("time",)); v.units = "days since 1993-01-01"; v.calendar = "gregorian"; v[:] = t[ts]
        v = ds.createVariable("lat", "f4", ("lat",)); v.units = "degrees_north"; v[:] = olat
        v = ds.createVariable("lon", "f4", ("lon",)); v.units = "degrees_east"; v[:] = olon
        dims = ("time", "lat", "lon"); chunks = [1, len(olat), len(olon)]
        if kind == "3d":
            ds.createDimension("depth", zs.stop - zs.start)
            v = ds.createVariable("depth", "f4", ("depth",)); v.units = "m"; v.positive = "down"; v[:] = z[zs]
            dims = ("time", "depth", "lat", "lon"); chunks = [1, zs.stop - zs.start] + chunks[1:]
        v = ds.createVariable(name, "i2", dims, zlib=True, complevel=6, shuffle=True, chunksizes=chunks,
                              fill_value=np.int16(-32768))
        v.scale_factor = np.float32((hi - lo) / 65000.0); v.add_offset = np.float32((hi + lo) / 2.0); v.units = units
        v[:] = np.ma.masked_invalid(np.clip(A, lo, hi))
        ds.close()
        written.append((name, fn, kind))
    return written

STD_VARS = {
    "temp":        ("thetao", "3d", 1.0, (-5, 40), "degC"),
    "salt":        ("so", "3d", 1.0, (0, 45), "psu"),
    "u":           ("uo_rotate", "3d", 1.0, (-3, 3), "m s-1"),
    "v":           ("vo_rotate", "3d", 1.0, (-3, 3), "m s-1"),
    "o2":          ("o2", "3d", O2_TO_MGL, (0, 20), "mg L-1"),
    "temp-surf":   ("tos", "2d", 1.0, (-5, 40), "degC"),
    "salt-surf":   ("sos", "2d", 1.0, (0, 45), "psu"),
    "temp-bottom": ("tob", "2d", 1.0, (-5, 40), "degC"),
    "o2-bottom":   ("btm_o2", "2d", O2_TO_MGL, (0, 20), "mg L-1"),
}

def write_forcing_csv(path, written, extra=()):
    with open(path, "w") as f:
        f.write("variable,file,nc_var,type,scale,offset\n")
        for name, fn, kind in written: f.write(f"{name},{fn},{name},{kind},1,0\n")
        for row in extra: f.write(",".join(map(str, row)) + "\n")

# ----------------------------------------------------------------------------
# ETOPO 2022 bathymetry
# ----------------------------------------------------------------------------
def _read_tif(path):
    import tifffile
    t = tifffile.TiffFile(path); p = t.pages[0]
    a = p.asarray().astype(np.float32)
    sx, sy = p.tags["ModelPixelScaleTag"].value[:2]; tie = p.tags["ModelTiepointTag"].value
    lon = tie[3] + (np.arange(a.shape[1]) + 0.5) * sx
    lat = tie[4] - (np.arange(a.shape[0]) + 0.5) * sy
    return a, lon, lat

def etopo_bathymetry(grid, tiles, out_path, min_ocean_fraction=0.3):
    """Box-average ETOPO elevation (m) onto the model grid; depth = -mean(ocean elevation)."""
    acc = np.zeros((grid.ny, grid.nx)); n_ocean = np.zeros_like(acc); n_all = np.zeros_like(acc)
    for tp in tiles:
        a, lon, lat = _read_tif(tp)
        ix = np.floor((lon - grid.lon0) / grid.cs).astype(int); iy = np.floor((lat - grid.lat0) / grid.cs).astype(int)
        cols = np.where((ix >= 0) & (ix < grid.nx))[0]; rows = np.where((iy >= 0) & (iy < grid.ny))[0]
        if len(cols) == 0 or len(rows) == 0: continue
        sub = a[np.ix_(rows, cols)]; I = np.broadcast_to(ix[cols], sub.shape); J = np.broadcast_to(iy[rows][:, None], sub.shape)
        ocean = sub < 0
        np.add.at(n_all, (J, I), 1); np.add.at(n_ocean, (J, I), ocean); np.add.at(acc, (J, I), np.where(ocean, -sub, 0))
    frac = np.where(n_all > 0, n_ocean / np.maximum(n_all, 1), 0)
    depth = np.where(frac >= min_ocean_fraction, acc / np.maximum(n_ocean, 1), np.nan)
    ds = netCDF4.Dataset(out_path, "w")
    ds.title = "Sea-floor depth on the model grid from ETOPO 2022 (15 arc-second)"
    ds.source = "NOAA NCEI ETOPO 2022 v1 15s surface elevation, doi:10.25921/fd45-gt74"
    ds.createDimension("lat", grid.ny); ds.createDimension("lon", grid.nx)
    ds.createVariable("lat", "f4", ("lat",))[:] = grid.lat; ds.createVariable("lon", "f4", ("lon",))[:] = grid.lon
    v = ds.createVariable("depth", "f4", ("lat", "lon"), zlib=True, fill_value=np.float32(np.nan))
    v.units = "m"; v.positive = "down"; v.long_name = "mean sea-floor depth of ocean pixels"; v[:] = depth
    v = ds.createVariable("ocean_fraction", "f4", ("lat", "lon"), zlib=True); v.units = "1"; v[:] = frac
    ds.close()
    return depth, frac

# ----------------------------------------------------------------------------
# Habitat rasters
# ----------------------------------------------------------------------------
def load_usseabed(paths, bbox, max_top=0.1):
    """usSEABED EXT/PRS text files -> array [lat, lon, gravel, sand, mud, rock] (percent; -99 missing)."""
    x0, x1, y0, y1 = bbox; rows = []
    for p in paths:
        r = csv.reader(open(p, encoding="latin1")); h = [c.lower() for c in next(r)]
        ix = [h.index(k) for k in ("latitude", "longitude", "sampletop", "gravel", "sand", "mud", "rockmshp")]
        for row in r:
            try: v = [float(row[i]) for i in ix]
            except Exception: continue
            if x0 <= v[1] <= x1 and y0 <= v[0] <= y1 and v[2] <= max_top:
                rows.append([v[0], v[1], v[3], v[4], v[5], v[6]])
    return np.array(rows)

def idw(points_xy, values, grid, power=2, k=12, max_dist_deg=0.5, beyond="nearest"):
    from scipy.spatial import cKDTree
    X, Y = np.meshgrid(grid.lon, grid.lat)
    tree = cKDTree(points_xy); d, i = tree.query(np.c_[X.ravel(), Y.ravel()], k=min(k, len(values)))
    d = np.maximum(d, 1e-6); w = 1.0 / d ** power; w[d > max_dist_deg] = 0
    num = (w * values[i]).sum(1); den = w.sum(1)
    out = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
    if beyond == "nearest":                                      # beyond range: nearest sample
        fill = values[i[:, 0]]
    else:                                                        # beyond range: a constant (e.g. 0)
        fill = np.full(out.shape, float(beyond))
    return np.where(np.isfinite(out), out, fill).reshape(grid.ny, grid.nx)

def sediments_from_usseabed(pts, grid):
    """-> dict gravel/sand/mud/hard_bottom fractions of the sea floor (sum to 1)."""
    tex = pts[(pts[:, 2] >= 0) & (pts[:, 3] >= 0) & (pts[:, 4] >= 0)]
    tot = tex[:, 2:5].sum(1); tex = tex[tot > 0]; shares = tex[:, 2:5] / tex[:, 2:5].sum(1, keepdims=True)
    xy = tex[:, [1, 0]]
    G, S, M = (idw(xy, shares[:, c], grid) for c in range(3))
    rk = pts[pts[:, 5] >= 0]
    # Rock is only known near samples: unsampled sea floor defaults to sediment (rock = 0).
    R = idw(rk[:, [1, 0]], np.clip(rk[:, 5] / 100.0, 0, 1), grid, max_dist_deg=0.25, beyond=0.0) \
        if len(rk) > 20 else np.zeros_like(G)
    R = np.nan_to_num(R)
    T = G + S + M
    return {"gravel": (1 - R) * G / T, "sand": (1 - R) * S / T, "mud": (1 - R) * M / T, "hard_bottom": R}

def polygon_cover(grid, layers, class_map, sub=10, to_lonlat=None):
    """
    Fraction of each model cell covered by each habitat type from polygon layers.
    layers: list of (path, layer_name_or_None, class_field_function(row)->key)
    class_map: key -> {habitat: weight} (weights sum to 1; {} = not sea floor, e.g. land)
    Sub-cell sampling at sub x sub points per cell. Returns (cover dict, mapped fraction, land fraction).
    """
    import pyogrio, shapely
    from pyproj import Transformer
    xs = grid.lon0 + (np.arange(grid.nx * sub) + 0.5) * grid.cs / sub
    ys = grid.lat0 + (np.arange(grid.ny * sub) + 0.5) * grid.cs / sub
    PX, PY = np.meshgrid(xs, ys)
    hab_names = sorted({h for w in class_map.values() for h in w})
    acc = {h: np.zeros(PX.shape, np.float32) for h in hab_names}
    mapped = np.zeros(PX.shape, bool); land = np.zeros(PX.shape, bool)
    for path, layer, keyfun in layers:
        meta, _fids, geom, fields = pyogrio.raw.read(path, layer=layer)
        crs = meta.get("crs") or "EPSG:4269"
        geoms = shapely.from_wkb(geom, on_invalid="fix")
        tf = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        qx, qy = tf.transform(PX.ravel(), PY.ravel())
        pts = shapely.points(qx, qy)
        tree = shapely.STRtree(geoms)
        pi, gi = tree.query(pts, predicate="within")
        names = list(meta["fields"])
        recs = {n: fields[k] for k, n in enumerate(names)}
        keys = [keyfun({n: recs[n][g] for n in names}) for g in range(len(geoms))]
        for p, g in zip(pi, gi):
            k = keys[g]
            if k not in class_map: continue
            w = class_map[k]
            r, c = divmod(p, PX.shape[1])
            if mapped[r, c]: continue
            mapped[r, c] = True
            if not w: land[r, c] = True; continue
            for h, x in w.items(): acc[h][r, c] = x
    def agg(A): return A.reshape(grid.ny, sub, grid.nx, sub).mean(axis=(1, 3))
    return {h: agg(a) for h, a in acc.items()}, agg(mapped.astype(np.float32)), agg(land.astype(np.float32))

def write_habitat_nc(path, grid, cover, title, source, comment):
    ds = netCDF4.Dataset(path, "w")
    ds.title = title; ds.source = source; ds.comment = comment
    ds.createDimension("lat", grid.ny); ds.createDimension("lon", grid.nx)
    ds.createVariable("lat", "f4", ("lat",))[:] = grid.lat; ds.createVariable("lon", "f4", ("lon",))[:] = grid.lon
    for k, a in sorted(cover.items()):
        v = ds.createVariable(k, "f4", ("lat", "lon"), zlib=True); v.units = "1"
        v.long_name = f"fractional cover of {k}"; v[:] = np.round(np.nan_to_num(np.clip(a, 0, 1)), 4)
    ds.close()

# ----------------------------------------------------------------------------
# Zones
# ----------------------------------------------------------------------------
def eez_from_usseabed_arcs(path, bbox):
    """The usSEABED `useez` basemap stores EEZ limits as arcs; polygonise those
    intersecting `bbox` (lon0, lon1, lat0, lat1) into the enclosed EEZ area(s)."""
    import shapely, pyogrio
    meta, _fids, geom, fields = pyogrio.raw.read(path)
    lines = [g for g in shapely.from_wkb(geom, on_invalid="fix")
             if g is not None and shapely.intersects(g, shapely.box(bbox[0], bbox[2], bbox[1], bbox[3]))]
    polys = shapely.get_parts(shapely.polygonize(lines))
    return shapely.union_all(polys) if len(polys) else None

def zone_masks(grid, boxes=None, polygons=None, geoms=None, sub=5):
    """boxes: name -> [(lon0, lon1, lat0, lat1), ...]; polygons: name -> (path, layer, filter(row)->bool);
    geoms: name -> shapely geometry (lon/lat)."""
    import shapely, pyogrio
    xs = grid.lon0 + (np.arange(grid.nx * sub) + 0.5) * grid.cs / sub
    ys = grid.lat0 + (np.arange(grid.ny * sub) + 0.5) * grid.cs / sub
    PX, PY = np.meshgrid(xs, ys); out = {}
    for name, bl in (boxes or {}).items():
        m = np.zeros(PX.shape, bool)
        for (a, b, c, d) in bl: m |= (PX >= a) & (PX <= b) & (PY >= c) & (PY <= d)
        out[name] = m.reshape(grid.ny, sub, grid.nx, sub).mean(axis=(1, 3))
    import shapely as _sh
    for name, g in (geoms or {}).items():
        m = _sh.contains_xy(g, PX.ravel(), PY.ravel()).reshape(PX.shape)
        out[name] = m.reshape(grid.ny, sub, grid.nx, sub).mean(axis=(1, 3))
    for name, (path, layer, flt) in (polygons or {}).items():
        meta, _fids, geom, fields = pyogrio.raw.read(path, layer=layer)
        names = list(meta["fields"]); geoms = shapely.from_wkb(geom, on_invalid="fix")
        keep = [g for k, g in enumerate(geoms) if flt({n: fields[j][k] for j, n in enumerate(names)})]
        u = shapely.union_all(keep)
        m = shapely.contains_xy(u, PX.ravel(), PY.ravel()).reshape(PX.shape)
        out[name] = m.reshape(grid.ny, sub, grid.nx, sub).mean(axis=(1, 3))
    return out

def write_zones_nc(path, grid, zones, comment):
    ds = netCDF4.Dataset(path, "w"); ds.comment = comment
    ds.createDimension("lat", grid.ny); ds.createDimension("lon", grid.nx)
    ds.createVariable("lat", "f4", ("lat",))[:] = grid.lat; ds.createVariable("lon", "f4", ("lon",))[:] = grid.lon
    for k, a in zones.items():
        v = ds.createVariable(k, "f4", ("lat", "lon"), zlib=True); v.units = "1"; v[:] = np.round(a, 3)
    ds.close()

# ----------------------------------------------------------------------------
# dbSEABED (Gulf of Mexico grids; mirrors fetch_dbseabed in src/seabed.jl)
# ----------------------------------------------------------------------------
DBSEABED = "https://csdms.colorado.edu/pub/data/dbSEABED/gomex_{}.tif"
def dbseabed_layers(grid, cache, min_cover=0.005):
    """gravel/sand/mud = (1 - rock) x re-closed shares; hard_bottom = exposed rock (fractions)."""
    names = {"gravel": "codaGVL_idw3d", "sand": "codaSND_idw3d", "mud": "codaMUD_idw3d", "rock": "rck_idw3d"}
    R = {}
    for k, n in names.items():
        a, lon, lat = _read_tif(fetch(DBSEABED.format(n), os.path.join(cache, f"gomex_{n}.tif")))
        a = np.where(a == -99, np.nan, a) / 100.0
        R[k] = _binavg(a, lon, lat, grid)
    tot = R["gravel"] + R["sand"] + R["mud"]; rock = np.clip(np.nan_to_num(R["rock"]), 0, 1)
    out = {}
    for k in ("gravel", "sand", "mud"):
        v = np.where(np.isfinite(tot) & (tot > 0), (1 - rock) * R[k] / np.where(tot > 0, tot, 1), 0.0)
        out[k] = np.where(v < min_cover, 0.0, v)
    out["hard_bottom"] = np.where(rock >= min_cover, rock, 0.0)
    return out
