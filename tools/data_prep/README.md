# Example data builders

Large example inputs (ocean forcing) are **not stored in git**. Every directory that
needs them has a `data_manifest.csv`. The first time a scenario needs the data,
SwimmingIndividuals downloads a prebuilt bundle from the GitHub Release; if that fails
it runs the manifest's `build` command (see `src/data_manager.jl` and
`docs/examples.md`).

| Script | Purpose |
|---|---|
| `si_prep.py` | Shared helpers: CEFI MOM6 subsetting (kerchunk byte ranges), ETOPO 2022 bathymetry, usSEABED / dbSEABED sediments, polygon habitat cover, zones |
| `build_forcing.py <data_dir> [cache]` | Rebuild `<data_dir>/forcing/cefi_*.nc` from `<data_dir>/forcing_spec.csv` (the automatic fallback) |
| `make_bundles.py <out_dir> [tag]` | Package forcing into release bundles and rewrite every `data_manifest.csv` (maintainers) |
| `../../examples/SEDAR/data_prep/build_region.py <Region> <cache>` | Regional grid, bathymetry, habitat and zones for the SEDAR examples |
| `../../examples/*/data_prep/*.py` | Builders of the other examples |

Install the Python requirements once:

```bash
python3 -m pip install -r tools/data_prep/requirements.txt
```

To publish new bundles (maintainers):

```bash
python3 tools/data_prep/make_bundles.py /tmp/bundles data-v2
gh release create data-v2 /tmp/bundles/*.tar.gz --title "Example data v2"
```

Then commit the rewritten `data_manifest.csv` files.
