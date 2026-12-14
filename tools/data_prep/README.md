# Example data builders

Large example inputs (ocean forcing) are **not stored in git**, on any branch. Every
directory that needs them has a `data_manifest.csv` and a `forcing_spec.csv`. The first
time a scenario needs the data, SwimmingIndividuals runs the manifest's `fetch` command,
`get_example_data.R`, which downloads the missing files from NOAA CEFI MOM6 into the
directory's `forcing/` folder (ignored by git). See `src/data_manager.jl` and
`docs/examples.md`.

| Script | Purpose |
|---|---|
| `get_example_data.R [data_dir ...]` | Download the missing `<data_dir>/forcing/cefi_*.nc` from `<data_dir>/forcing_spec.csv` (every example when no directory is given). Needs R with `curl`, `jsonlite`, `ncdf4`. Run automatically by the model |
| `si_prep.py` | Shared helpers: CEFI MOM6 subsetting (kerchunk byte ranges), ETOPO 2022 bathymetry, usSEABED / dbSEABED sediments, polygon habitat cover, zones |
| `build_forcing.py <data_dir> [cache]` | Rebuild `<data_dir>/forcing/cefi_*.nc` from `<data_dir>/forcing_spec.csv` (Python version of `get_example_data.R`, used by the regional builders) |
| `../../examples/SEDAR/data_prep/build_region.py <Region> <cache>` | Regional grid, bathymetry, habitat and zones for the SEDAR examples |
| `../../examples/*/data_prep/*.py` | Builders of the other examples |

The Python builders are for maintainers. Install their requirements once:

```bash
python3 -m pip install -r tools/data_prep/requirements.txt
```
