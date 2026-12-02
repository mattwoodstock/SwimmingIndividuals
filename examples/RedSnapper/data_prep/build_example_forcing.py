#!/usr/bin/env python3
"""
Builds the bundled, size-reduced example forcing for the Red Snapper scenario
(examples/RedSnapper/ocean_forcing_2019.nc) from the NOAA CEFI regional MOM6
NWA12 hindcast (release r20250715) on AWS Open Data:
    s3://noaa-oar-cefi-regional-mom6-pds/northwest_atlantic/full_domain/hindcast/

It reads only the needed byte ranges through CEFI's kerchunk reference JSONs
(the same approach as `fetch_ocean_data` in src/ocean_fetch.jl), then
  * keeps 2019 monthly records, native MOM6 z levels down to ~212 m,
  * bin-averages the 1/12 deg regridded product onto the example 0.1 deg grid,
  * packs to int16 (scale/offset) with zlib so the file is small enough for git.

The SwimmingIndividuals loader (src/ocean_forcing.jl) still performs vertical
regridding (native z -> model depth layers) and horizontal regridding, so a
full-resolution file from `fetch_ocean_data` drops in with no other changes.

Requirements: numpy, requests, netCDF4.  Usage:
    python3 build_example_forcing.py OUT.nc [ocean_static.nc]
"""
import sys, json, zlib, base64, itertools, functools, datetime
import numpy as np, requests, netCDF4

BASE = ("https://noaa-oar-cefi-regional-mom6-pds.s3.amazonaws.com/northwest_atlantic/"
        "full_domain/hindcast/monthly/regrid/r20250715/")
STATIC = ("https://noaa-oar-cefi-regional-mom6-pds.s3.amazonaws.com/northwest_atlantic/"
          "full_domain/hindcast/daily/raw/r20230520/ocean_static.nc")
TAG = ".nwa.full.hcast.monthly.regrid.r20250715.199301-202312"

# Example model grid (must match examples/RedSnapper/grid.csv)
LON0, LAT0, CS, NX, NY = -98.0, 24.0, 0.1, 170, 70
YEAR, ZMAX = 2019, 215.0
O2_TO_MGL = 1.025 * 32000.0

VARS3D = {"thetao": "thetao", "so": "so", "uo": "uo_rotate", "vo": "vo_rotate", "o2": "o2"}
VARS2D = {"tob": "tob", "btm_o2": "btm_o2", "zos": "zos"}

def s3url(u):
    if u.startswith("s3://"):
        b, k = u[5:].split("/", 1)
        return f"https://{b}.s3.amazonaws.com/{k}"
    return u

@functools.lru_cache(None)
def refs(var):
    return requests.get(BASE + var + TAG + ".json", timeout=120).json()["refs"]

def decode(meta, raw):
    for f in reversed(meta["filters"] or []):
        if f["id"] == "zlib":
            raw = zlib.decompress(raw)
        elif f["id"] == "shuffle":
            es = f["elementsize"]
            raw = np.frombuffer(raw, np.uint8).reshape(es, -1).T.copy().tobytes()
        else:
            raise ValueError(f"unsupported filter {f}")
    if meta.get("compressor"):
        raise ValueError(f"unsupported compressor {meta['compressor']}")
    return np.frombuffer(raw, np.dtype(meta["dtype"]))

def get_chunk(r, name, key, meta):
    ref = r.get(f"{name}/{key}")
    if ref is None:
        return np.full(meta["chunks"], np.nan, np.dtype(meta["dtype"]))
    if isinstance(ref, str):
        raw = base64.b64decode(ref[7:]) if ref.startswith("base64:") else ref.encode()
    else:
        url, off, ln = ref
        for attempt in range(5):
            try:
                resp = requests.get(s3url(url), headers={"Range": f"bytes={off}-{off+ln-1}"}, timeout=300)
                resp.raise_for_status(); raw = resp.content; break
            except Exception as e:
                if attempt == 4: raise
    return decode(meta, raw).reshape(meta["chunks"])

def read(var, name, sl):
    r = refs(var)
    meta = json.loads(r[f"{name}/.zarray"]); shape, cs = meta["shape"], meta["chunks"]
    sl = [s if s is not None else slice(0, n) for s, n in zip(sl, shape)]
    out = np.empty([s.stop - s.start for s in sl], np.dtype(meta["dtype"]))
    for idx in itertools.product(*[range(s.start // c, (s.stop - 1) // c + 1) for s, c in zip(sl, cs)]):
        c = get_chunk(r, name, ".".join(map(str, idx)), meta)
        src, dst = [], []
        for i, s, cl in zip(idx, sl, cs):
            a, b = max(s.start, i * cl), min(s.stop, (i + 1) * cl)
            src.append(slice(a - i * cl, b - i * cl)); dst.append(slice(a - s.start, b - s.start))
        out[tuple(dst)] = c[tuple(src)]
    return out

def binavg(field, slon, slat):
    """Average the last two (lat, lon) dims of `field` onto the model grid."""
    ix = np.floor((slon - LON0) / CS).astype(int); iy = np.floor((slat - LAT0) / CS).astype(int)
    lead = field.shape[:-2]
    acc = np.zeros(lead + (NY, NX)); cnt = np.zeros(lead + (NY, NX))
    for j, yy in enumerate(iy):
        if not 0 <= yy < NY: continue
        for i, xx in enumerate(ix):
            if not 0 <= xx < NX: continue
            v = field[..., j, i]; ok = np.isfinite(v)
            acc[..., yy, xx] += np.where(ok, v, 0); cnt[..., yy, xx] += ok
    with np.errstate(invalid="ignore"):
        return np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)

def main(out, static_path=None):
    lat = read("thetao", "lat", [None]); lon = read("thetao", "lon", [None])
    z = read("thetao", "z_l", [None]); t = read("thetao", "time", [None])
    dates = [datetime.date(1993, 1, 1) + datetime.timedelta(days=float(x)) for x in t]
    it = [k for k, d in enumerate(dates) if d.year == YEAR]
    ts = slice(it[0], it[-1] + 1)
    xs = slice(int(np.searchsorted(lon, LON0)) - 1, int(np.searchsorted(lon, LON0 + NX * CS)) + 1)
    ys = slice(int(np.searchsorted(lat, LAT0)) - 1, int(np.searchsorted(lat, LAT0 + NY * CS)) + 1)
    zs = slice(0, int(np.searchsorted(z, ZMAX)))
    slon, slat, zz = lon[xs], lat[ys], z[zs]
    print("subset", ts, zs, ys, xs, flush=True)

    ds = netCDF4.Dataset(out, "w")
    ds.title = "SwimmingIndividuals Red Snapper example forcing (NOAA CEFI NWA12 MOM6-COBALT hindcast r20250715, 2019 monthly)"
    ds.source = BASE
    ds.references = "Ross et al. 2023, GMD 16:6943 (doi:10.5194/gmd-16-6943-2023); data doi:10.5281/zenodo.7893386"
    ds.history = "Bin-averaged to 0.1 deg; native z levels to ~212 m; int16 packed."
    ds.createDimension("time", None); ds.createDimension("depth", len(zz))
    ds.createDimension("lat", NY); ds.createDimension("lon", NX)
    v = ds.createVariable("time", "f8", ("time",)); v.units = "days since 1993-01-01"; v.calendar = "gregorian"; v[:] = t[ts]
    v = ds.createVariable("depth", "f4", ("depth",)); v.units = "m"; v.positive = "down"; v[:] = zz
    v = ds.createVariable("lat", "f4", ("lat",)); v.units = "degrees_north"; v[:] = LAT0 + (np.arange(NY) + 0.5) * CS
    v = ds.createVariable("lon", "f4", ("lon",)); v.units = "degrees_east"; v[:] = LON0 + (np.arange(NX) + 0.5) * CS

    def packed(name, dims, data, units, lo, hi):
        sc = (hi - lo) / 65000.0; off = (hi + lo) / 2.0
        v = ds.createVariable(name, "i2", dims, zlib=True, complevel=6, fill_value=np.int16(-32768))
        v.scale_factor = np.float32(sc); v.add_offset = np.float32(off); v.units = units
        v[:] = np.ma.masked_invalid(np.clip(data, lo, hi))

    ranges = {"thetao": (-5, 40, "degC"), "so": (0, 45, "psu"), "uo": (-3, 3, "m s-1"),
              "vo": (-3, 3, "m s-1"), "o2": (0, 20, "mg L-1"), "tob": (-5, 40, "degC"),
              "btm_o2": (0, 20, "mg L-1"), "zos": (-2, 2, "m")}
    # COBALT dissolved O2 is mol kg-1: x 1.025 kg L-1 x 32000 mg mol-1 -> mg L-1
    conv = {"o2": O2_TO_MGL, "btm_o2": O2_TO_MGL}
    for name, var in VARS3D.items():
        print("reading", var, flush=True)
        d = read(var, var, [ts, zs, ys, xs]).astype(np.float64) * conv.get(name, 1.0)
        lo, hi, u = ranges[name]; packed(name, ("time", "depth", "lat", "lon"), binavg(d, slon, slat), u, lo, hi)
    for name, var in VARS2D.items():
        print("reading", var, flush=True)
        d = read(var, var, [ts, ys, xs]).astype(np.float64) * conv.get(name, 1.0)
        lo, hi, u = ranges[name]; packed(name, ("time", "lat", "lon"), binavg(d, slon, slat), u, lo, hi)

    # Static bathymetry from the native-grid ocean_static file (positive depth, m)
    if static_path is None:
        static_path = out + ".static.nc"
        open(static_path, "wb").write(requests.get(STATIC, timeout=300).content)
    st = netCDF4.Dataset(static_path)
    dep = np.where(st["wet"][:] > 0, st["deptho"][:], np.nan).astype(float)
    glon, glat = st["geolon"][:], st["geolat"][:]
    ix = np.floor((glon - LON0) / CS).astype(int); iy = np.floor((glat - LAT0) / CS).astype(int)
    acc = np.zeros((NY, NX)); cnt = np.zeros((NY, NX))
    ok = (ix >= 0) & (ix < NX) & (iy >= 0) & (iy < NY) & np.isfinite(dep)
    np.add.at(acc, (iy[ok], ix[ok]), dep[ok]); np.add.at(cnt, (iy[ok], ix[ok]), 1)
    bath = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    v = ds.createVariable("deptho", "f4", ("lat", "lon"), zlib=True, fill_value=np.float32(np.nan))
    v.units = "m"; v.long_name = "sea floor depth (positive down)"; v[:] = bath
    ds.close(); print("wrote", out)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
