"""Build the protected-species examples (marine mammals and sea turtles).

    python3 examples/ProtectedSpecies/build_examples.py

Reads species_table.csv and writes one example per species and region:

    examples/ProtectedSpecies/<Region>/<Species>/

Each example reuses the regional grid, bathymetry, habitat, fishery zones, food web
and ocean forcing of the SEDAR examples (examples/SEDAR/<Region>/data). Where the
regional food web already holds the species as a resource group (Bottlenose Dolphin
in the Gulf and South Atlantic webs), the example gets its own copy of the resource
files without that group, so the species is not modelled twice. Species whose diet
group is missing from a regional web (gelatinous zooplankton in the Caribbean) get
it added to their local copy (`add_resource`).

The agents are air breathers: Type = pelagic_diver (dive cycles between the surface
and the depth range in the traits), no advection, no oxygen limit. Energetics use the
taxon classes of src/energy.jl (MR_type 2 = mammal, 6 = reptile). Fisheries are
bycatch and vessel-strike fleets with no retention: every encounter is a release with
the given post-release mortality.
"""
import csv
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "SEDAR"))
import build_examples as sedar  # noqa: E402

SEDAR_DATA = "../../../SEDAR/{region}/data"
REGION_NAME = sedar.REGION_NAME
wcsv, read, fnum = sedar.wcsv, sedar.read, sedar.fnum

def folder(name):
    return sedar.folder(name.replace("'", ""))

TRAIT_COLS = sedar.TRAIT_COLS + ["FMR_coef", "Diet"]

def extra(s):
    return sedar.extra_traits(s)

def traits_row(s):
    ra, rb, rq = (s.get("resp") or "0.6;-0.25;0.069").split(";")
    birth = float(s["birth_size"])
    row = [s["species"], s["short"], "pelagic_diver", 1, int(s["mr_type"]), s["biomass"], fnum(birth), s["max_size"],
           s["max_age"], s["lwr_a"], s["lwr_b"], s["swim"], s["surface_interval"], s["dive_interval"],
           s["dive_min_day"], s["dive_max_day"], s["dive_min_night"], s["dive_max_night"], s["min_prey"], s["max_prey"],
           s["energy"], 0.1, 0.05 if s["mr_type"] == "2" else 0.03, 1.0, 0.5, fnum(birth), 1, s["hatch_survival"],
           s["school"], s["lmat"], ra, rb, rq, 1.5, s["m"], s["move_km"], "surface", 0, 300, 2, 1, 1, 1,
           s["tmin"], s["tmax"], 0, 1, s["linf"], s["k"], s["t0"]]
    return row + [s.get("fmr_coef") or "", s.get("diet") or ""]

def zdist_row(s, day):
    lo = float(s["dive_min_day" if day else "dive_min_night"]); hi = float(s["dive_max_day" if day else "dive_max_night"])
    mu = [2, max(3, (lo + hi) / 2), max(4, hi)]
    sg = [2, max(2, (hi - lo) / 4), max(2, (hi - lo) / 6)]
    return [s["species"], s["short"], "Distribution"] + [fnum(x) for x in mu + sg] + [0.5, 0.3, 0.2]

def envi_rows(s):
    return [[s["species"], s["temp_var"], s["tmin"], s["topt_lo"], s["topt_hi"], s["tmax"]],
            [s["species"], "bathymetry", s["dmin"], s["dopt_lo"], s["dopt_hi"], s["dmax"]]]

def benthic_rows(s, header):
    out = []
    for item in [x for x in (s["hab_adult"] or "").split("|") if x]:
        typ, att = item.split(":")
        row = {"species": s["species"], "structure_type": typ, "attraction": att, "min_length": 0, "max_length": 100000}
        if float(att) >= 3:
            row.update(fidelity="0.9", refuge="0", height_band_m="20")
        out.append([row.get(h, "") for h in header])
    return out

def fishery_rows(s, grid):
    """Bycatch / vessel-strike fleets: Name:annual_mortality:release_mortality:zmax.
    Nothing is retained (SlotMin above any size), so each encounter is a release with
    post-release mortality `release_mortality`; the daily encounter probability is
    annual_mortality / (365 * release_mortality)."""
    x0, x1, y0, y1 = grid
    rows = []
    for spec in [t for t in s["threats"].split("|") if t]:
        name, rate, rel, zmax = spec.split(":")
        rate, rel = float(rate), float(rel)
        rows.append([f"{s['short']}_{name}", s["species"], "target", "logistic", fnum(0.5 * float(s["birth_size"])), 0.05,
                     0, 0, 1e6, 0, 365, x0, x1, y0, y1, 0, zmax, 100000, 100000, 0, 1000, "fixed", 0, 0, 0, 0, 0,
                     fnum(rel), 0, f"{rate / (365 * rel):.3g}"])
    return rows

def params_rows(nres):
    out = []
    for n, v, d in sedar.params_rows():
        if n == "numresource":
            v = nres
        if n == "advection":
            v, d = 0, "Air breathers swim against currents (no passive drift)"
        if n == "init_population":
            d = "Start from the stable age/size structure (Linf, K, t0, M)"
        out.append((n, v, d))
    return out

def local_web(s, region, d):
    """Resource files for this example: the regional SEDAR web, minus the species'
    own resource group, plus any group named in `add_resource` (copied from the Gulf
    web). Returns (files.csv entries, resource names, envi rows, benthic rows, header)."""
    src = os.path.join(os.path.dirname(HERE), "SEDAR", region, "data")
    gulf = os.path.join(os.path.dirname(HERE), "SEDAR", "GulfOfMexico", "data")
    drop = {x for x in (s.get("drop_resource") or "").split(";") if x}
    add = [x for x in (s.get("add_resource") or "").split(";") if x]
    base = SEDAR_DATA.format(region=region)
    names = ("resource_traits.csv", "z_pool_distributions_day.csv", "z_pool_distributions_night.csv",
             "growth_seasonality.csv")
    keys = ("resource_trait", "resource_z_dist_day", "resource_z_dist_night", "growth_seasonality")
    tables = {n: read(os.path.join(src, n)) for n in names}
    ben_all = read(os.path.join(src, "resource_benthic_pref.csv"))
    env_all = read(os.path.join(src, "resource_envi_pref.csv"))
    if drop or add:
        for n in names:
            t = [r for r in tables[n] if r and r[0] not in drop]
            for a in add:
                t += [r for r in read(os.path.join(gulf, n))[1:] if r and r[0] == a]
            tables[n] = t
            wcsv(os.path.join(d, n), t[0], t[1:])
        for a in add:
            env_all += [r for r in read(os.path.join(gulf, "resource_envi_pref.csv"))[1:] if r and r[0] == a]
            ben_all += [r for r in read(os.path.join(gulf, "resource_benthic_pref.csv"))[1:] if r and r[0] == a]
        entries = list(zip(keys, names))
    else:
        entries = [(k, f"{base}/{n}") for k, n in zip(keys, names)]
    res = [r[0] for r in tables["resource_traits.csv"][1:] if r]
    env = [r for r in env_all[1:] if r and r[0] in res]
    ben = [r for r in ben_all[1:] if r and r[0] in res]
    return entries, res, env, ben, ben_all[0]

def ocean_forcing(region, d):
    rows = read(os.path.join(os.path.dirname(HERE), "SEDAR", region, "data", "ocean_forcing.csv"))
    out = [rows[0]]
    for r in rows[1:]:
        if r:
            r = list(r); r[1] = r[1].replace("../data/", SEDAR_DATA.format(region=region) + "/"); out.append(r)
    wcsv(os.path.join(d, "ocean_forcing.csv"), out[0], out[1:])

def readme(s, d, region):
    fl = folder(s["species"])
    threats = "; ".join(f"{t.split(':')[0]} ({float(t.split(':')[1]) * 100:.2g}% per year, release mortality "
                        f"{float(t.split(':')[2]):.0%})" for t in s["threats"].split("|") if t)
    energ = (f"mammal field metabolic rate {s['fmr_coef']} kcal kg^-0.75 d^-1" if s["mr_type"] == "2"
             else f"reptile resting metabolism R = {s['resp'].split(';')[0]} · W^{s['resp'].split(';')[1]} · "
                  f"e^({s['resp'].split(';')[2]} T) (mg O2/day)")
    ex = extra(s)
    feeding = []
    if s.get("diet"):
        feeding.append(f"preys on {s['diet'].replace(';', ', ')} "
                       f"(prey/predator length {s['min_prey']}–{s['max_prey']})")
    if ex.get("Graze_Habitat"):
        feeding.append(f"grazes {ex['Graze_Habitat'].replace(';', ', ')} at up to {ex.get('Graze_Ration')} g/g/day "
                       f"({ex.get('Graze_ED')} J/g, egestion {ex.get('Egestion', 'default')})")
    with open(os.path.join(d, "README.md"), "w") as f:
        f.write(f"# {s['species']} (*{s['scientific']}*) — {REGION_NAME[region]}\n\n"
                f"Stock: **{s['stock']}**. Status: {s['status']}. Group: {s['group']}.\n\n"
                "| Input | Value |\n|---|---|\n"
                f"| Maximum size / age | {s['max_size']} mm {s['basis']} / {s['max_age']} y |\n"
                f"| Size at birth / hatching | {s['birth_size']} mm |\n"
                f"| Growth (VB) | L∞ {s['linf']} mm, K {s['k']} yr⁻¹, t₀ {s['t0']} |\n"
                f"| Length–weight | W(g) = {s['lwr_a']} · L(cm)^{s['lwr_b']} |\n"
                f"| Maturity / M | {s['lmat']} mm / {s['m']} yr⁻¹ |\n"
                f"| Energetics | MR_type {s['mr_type']}: {energ} |\n"
                f"| Feeding | {'; '.join(feeding) or 'size-based'} |\n"
                f"| Dives (day / night) | {s['dive_min_day']}–{s['dive_max_day']} m / {s['dive_min_night']}–{s['dive_max_night']} m; "
                f"{s['dive_interval']} min at depth, {s['surface_interval']} min at the surface |\n"
                f"| Depth range (optimum) | {s['dmin']}–{s['dmax']} m ({s['dopt_lo']}–{s['dopt_hi']}) |\n"
                f"| Temperature (optimum) | {s['tmin']}–{s['tmax']} °C ({s['topt_lo']}–{s['topt_hi']}) |\n"
                f"| {'Calving' if s['mr_type'] == '2' else 'Nesting / hatching'} season (Jan–Dec) | {s['calving'].replace(';', ' ')} |\n"
                f"| Habitat | {s['hab_adult'] or 'none (pelagic)'} |\n"
                f"| Human-caused mortality | {threats} |\n"
                f"| Biomass | {s['biomass']} t/km² over the domain |\n\n"
                f"**Sources.** {s['sources']}. Values marked as order-of-magnitude are placeholders for a stock "
                "assessment or survey estimate. See `examples/ProtectedSpecies/SOURCES.md` before research use; edit "
                "`examples/ProtectedSpecies/species_table.csv` and re-run `python3 examples/ProtectedSpecies/build_examples.py`.\n\n"
                f"Grid, habitat, food web and ocean forcing are those of the SEDAR {region} examples "
                f"(`examples/SEDAR/{region}/data`); forcing is downloaded on first run.\n\n"
                "```bash\n"
                f"julia run_scenario.jl examples/ProtectedSpecies/{region}/{fl}\n"
                "```\n")

def main():
    rows = list(csv.DictReader(open(os.path.join(HERE, "species_table.csv"), encoding="utf-8")))
    index = {}
    for s in rows:
        region = s["region"]
        data = os.path.join(os.path.dirname(HERE), "SEDAR", region, "data")
        g = {r[0]: r[1] for r in read(os.path.join(data, "grid.csv"))[1:]}
        bounds = (g["xllcorner"], g["xurcorner"], g["yllcorner"], g["yulcorner"])
        d = os.path.join(HERE, region, folder(s["species"]))
        os.makedirs(d, exist_ok=True)
        entries, res, renv, rben, ben_h = local_web(s, region, d)
        ex = extra(s)
        wcsv(os.path.join(d, "traits.csv"), TRAIT_COLS + list(ex), [traits_row(s) + list(ex.values())])
        zh = ["SpeciesLong", "SpeciesShort", "Type", "mu1", "mu2", "mu3", "sigma1", "sigma2", "sigma3", "lambda1", "lambda2", "lambda3"]
        wcsv(os.path.join(d, "z_distributions_day.csv"), zh, [zdist_row(s, True)])
        wcsv(os.path.join(d, "z_distributions_night.csv"), zh, [zdist_row(s, False)])
        wcsv(os.path.join(d, "envi_pref.csv"), ["species", "variable", "pref_min", "opt_min", "opt_max", "pref_max"],
             envi_rows(s) + renv)
        wcsv(os.path.join(d, "benthic_pref.csv"), ben_h, benthic_rows(s, ben_h) + rben)
        wcsv(os.path.join(d, "reproduction.csv"), ["Species", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug",
                                                     "Sep", "Oct", "Nov", "Dec"], [[s["species"]] + s["calving"].split(";")])
        topt = (float(s["topt_lo"]) + float(s["topt_hi"])) / 2
        wcsv(os.path.join(d, "recruitment_env.csv"), ["Species", "T_opt", "T_sd", "sigma_R", "dd_halfsat"],
             [[s["species"], fnum(topt), 4, 0.2, ""]])
        wcsv(os.path.join(d, "fishery.csv"), sedar.FISH_H, fishery_rows(s, bounds))
        wcsv(os.path.join(d, "params.csv"), ["Name", "Value", "Description"], params_rows(len(res)))
        ocean_forcing(region, d)
        base = SEDAR_DATA.format(region=region)
        files = [("scen_dir", f"examples/ProtectedSpecies/{region}/{folder(s['species'])}"), ("res_dir", "results/baseline"),
                 ("focal_trait", "traits.csv"), ("focal_z_dist_night", "z_distributions_night.csv"),
                 ("focal_z_dist_day", "z_distributions_day.csv"), ("grid", f"{base}/grid.csv"), ("params", "params.csv"),
                 ("fisheries", "fishery.csv"), ("envi_pref", "envi_pref.csv"), ("reproduction", "reproduction.csv"),
                 ("recruitment_env", "recruitment_env.csv"), ("ocean_forcing", "ocean_forcing.csv"),
                 ("benthic_raster", f"{base}/benthic_habitat.nc"), ("benthic_pref", "benthic_pref.csv")] + entries
        if region == "GulfOfMexico":
            files.append(("structures", f"{base}/structures.csv"))
        wcsv(os.path.join(d, "files.csv"), ["File", "Destination"], files)
        readme(s, d, region)
        index.setdefault(region, []).append(s)
    with open(os.path.join(HERE, "STOCKS.md"), "w") as f:
        f.write("# Protected species examples\n\nGenerated by `build_examples.py` from `species_table.csv`. "
                "Marine mammals and sea turtles on the SEDAR regional grids (see `SOURCES.md`).\n\n")
        for region, ss in index.items():
            f.write(f"## {REGION_NAME[region]}\n\n| Species | Folder | Stock | Status |\n|---|---|---|---|\n")
            for s in ss:
                f.write(f"| {s['species']} (*{s['scientific']}*) | `{region}/{folder(s['species'])}` | {s['stock']} | {s['status']} |\n")
            f.write("\n")
    print({k: len(v) for k, v in index.items()})

if __name__ == "__main__":
    main()
