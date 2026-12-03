# Florida Keys — Reef Fisheries, Marine Reserves and the 2023 Marine Heatwave

Yellowtail snapper (*Ocyurus chrysurus*) and mutton snapper (*Lutjanus analis*) on the Florida Keys reef tract, 2014–2023, with:

* **Fisheries focus:** commercial and recreational hook-and-line fleets with size limits and depth-dependent release mortality, and no-take reserves (Tortugas North and South Ecological Reserves, Dry Tortugas Research Natural Area, Western Sambo).
* **Climate and connectivity focus:** real MOM6 temperature, oxygen and Florida Current flow, 1993–2023, including the 2023 marine heatwave. Pelagic larvae drift in the currents from spawning sites toward nursery habitat.

| Scenario | Manifest | Question |
|---|---|---|
| Baseline | `files.csv` | Reserves in place, current habitat |
| No reserves | `files_no_reserves.csv` | How much do reserves protect spawners and supply fished areas (spillover)? |
| Coral loss | `files_coral_loss.csv` | Habitat change after the heatwave: from 2023-09-01, half of the coral cover becomes uncolonized hard bottom |

```bash
julia run_scenario.jl examples/FloridaKeys
julia run_scenario.jl examples/FloridaKeys files_no_reserves.csv
julia run_scenario.jl examples/FloridaKeys files_coral_loss.csv
```

## Data (all built by `data_prep/build_inputs.py`)

| Input | Source |
|---|---|
| Grid | 0.025° (~2.8 km), 83.2–79.9° W, 24.2–25.95° N; 20 × 10 m layers |
| Bathymetry (`bathymetry.nc`) | NOAA NCEI ETOPO 2022, 15 arc-second, box-averaged |
| Ocean forcing (`forcing/`) | NOAA CEFI MOM6-COBALT NWA12 hindcast, monthly 1993–2023: 3D T, S, u, v, O₂ (to 212 m), plus bottom T and O₂. Kept on its 1/12° grid; the model regrids it and fills nearshore cells that MOM6 treats as land. |
| Habitat (`benthic_habitat.nc`) | FWC Unified Florida Reef Tract Map v2.2, crosswalked to coral reef, hard bottom, rubble (as gravel), seagrass, mangrove, artificial reef, sand and mud. Unmapped sea floor uses USGS usSEABED gravel/sand/mud/rock samples. |
| Reserves (`fishery_zones.nc`) | **Approximate** coordinate boxes. Replace with official FKNMS/NPS boundaries for research use. |

## Parameterization notes

* **Habitat (`benthic_pref.csv`).** Juveniles (< 150 mm yellowtail, < 250 mm mutton) associate with seagrass and mangrove. Adults associate with coral reef and hard bottom; mutton snapper also use sand near reefs. Pelagic resource groups have no habitat preferences.
* **Life history.** Yellowtail: L∞ about 800 mm, maturity at 250 mm, M = 0.20, spawning April–September. Mutton: maturity at 420 mm, M = 0.11, spawning May–June. Both have a pelagic larval duration of about a month and drift at 15 m.
* **Regulations.** Size limits are 12 in. (yellowtail) and 16–18 in. (mutton). Quotas are illustrative.

All values are starting points for calibration, not a stock assessment.
