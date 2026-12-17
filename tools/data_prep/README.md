# Example data builders

Each example region ships a one-year default ocean forcing in its `forcing_1yr/`
folder, which the model repeats every year. The full multi-year record is **not stored
in git**, on any branch: `get_example_data.R` downloads it from NOAA CEFI MOM6 into the
region's `forcing/` folder (ignored by git), and the model uses it whenever it is there.
Each region's data directory has a `forcing_spec.csv` (what to download) and a
`data_manifest.csv` (how the model downloads a file that is missing altogether). See
`src/data_manager.jl` and `docs/examples.md`.

| Script | Purpose |
|---|---|
| `get_example_data.R [data_dir ...]` | Download the missing `<data_dir>/forcing/cefi_*.nc` from `<data_dir>/forcing_spec.csv` (every region when no directory is given). `--default` rebuilds the one-year defaults in `forcing_1yr/` from each spec's `default_year` (maintainers). Needs R with `curl`, `jsonlite`, `ncdf4` |
| `si_prep.py` | Shared helpers: CEFI MOM6 subsetting (kerchunk byte ranges), ETOPO 2022 bathymetry, usSEABED / dbSEABED sediments, polygon habitat cover, zones |
| `build_forcing.py <data_dir> [cache]` | Rebuild `<data_dir>/forcing/cefi_*.nc` from `<data_dir>/forcing_spec.csv` (Python version of `get_example_data.R`, used by the regional builders) |
| `../../examples/SEDAR/data_prep/build_region.py <Region> <cache>` | Regional grid, bathymetry, habitat and zones for the SEDAR examples |
| `../../examples/*/data_prep/*.py` | Builders of the other examples |

The Python builders are for maintainers. Install their requirements once:

```bash
python3 -m pip install -r tools/data_prep/requirements.txt
```
