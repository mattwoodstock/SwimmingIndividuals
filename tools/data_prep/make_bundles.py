#!/usr/bin/env python3
"""
Package the large example inputs (ocean forcing) of every example data directory
into .tar.gz bundles for a GitHub Release, and write each directory's
data_manifest.csv (bundle name, download URL, sha256, file list, build command).

The bundles are uploaded as assets of the release `TAG`; the files themselves are
ignored by git. src/data_manager.jl downloads a bundle the first time a scenario
needs it, and falls back to the `build` command if the download fails.

Usage: python3 tools/data_prep/make_bundles.py <out_dir> [TAG]
"""
import hashlib, os, sys, tarfile, glob

REPO = "mattwoodstock/SwimmingIndividuals"
ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
# data directory -> (bundle stem, files (globs, relative), build command)
DIRS = {
    "examples/GulfOfMexicoData": ("GulfOfMexicoData", ["forcing/*.nc"], "python3 tools/data_prep/build_forcing.py examples/GulfOfMexicoData"),
    "examples/SouthAtlantic": ("SouthAtlantic", ["forcing/*.nc"], "python3 tools/data_prep/build_forcing.py examples/SouthAtlantic"),
    "examples/FloridaKeys": ("FloridaKeys", ["forcing/*.nc"], "python3 tools/data_prep/build_forcing.py examples/FloridaKeys"),
    "examples/USCaribbean": ("USCaribbean", ["forcing/*.nc"], "python3 tools/data_prep/build_forcing.py examples/USCaribbean"),
    "examples/RedSnapper": ("RedSnapper", ["ocean_forcing_2019.nc"],
                            "python3 examples/RedSnapper/data_prep/build_example_forcing.py examples/RedSnapper/ocean_forcing_2019.nc"),
    "examples/SEDAR/GulfOfMexico/data": ("SEDAR-GulfOfMexico", ["forcing/*.nc"], "python3 tools/data_prep/build_forcing.py examples/SEDAR/GulfOfMexico/data"),
    "examples/SEDAR/SouthAtlantic/data": ("SEDAR-SouthAtlantic", ["forcing/*.nc"], "python3 tools/data_prep/build_forcing.py examples/SEDAR/SouthAtlantic/data"),
    "examples/SEDAR/Caribbean/data": ("SEDAR-Caribbean", ["forcing/*.nc"], "python3 tools/data_prep/build_forcing.py examples/SEDAR/Caribbean/data"),
}

def main(out, tag="data-v1"):
    os.makedirs(out, exist_ok=True)
    for d, (stem, globs, build) in DIRS.items():
        full = os.path.join(ROOT, d)
        files = sorted(os.path.relpath(p, full) for g in globs for p in glob.glob(os.path.join(full, g)))
        if not files:
            print("skip (no files):", d); continue
        bundle = f"{stem}-{tag}.tar.gz"; path = os.path.join(out, bundle)
        with tarfile.open(path, "w:gz", compresslevel=6) as t:
            for f in files:
                t.add(os.path.join(full, f), arcname=f)
        h = hashlib.sha256(open(path, "rb").read()).hexdigest()
        with open(os.path.join(full, "data_manifest.csv"), "w") as m:
            m.write("key,value\n")
            m.write(f"bundle,{bundle}\n")
            m.write(f"url,https://github.com/{REPO}/releases/download/{tag}/{bundle}\n")
            m.write(f"sha256,{h}\n")
            m.write(f"files,{';'.join(files)}\n")
            m.write(f"build,{build}\n")
        print(f"{bundle}: {os.path.getsize(path) / 1e6:.1f} MB, {len(files)} files")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "data-v1")
