"""Build the multispecies showcase scenarios.

    python3 examples/Showcase/build_showcase.py

Each region gets one scenario, examples/Showcase/<Region>, that combines several SEDAR
stock examples and protected-species examples into a single food web. The species
eat and are eaten by each other as well as by the resource groups. Each keeps its
own fisheries, closures and bycatch fleets. These scenarios drive the figures in
examples/Figures (R).

Inputs are merged from the single-species examples, so regenerate those first
(examples/SEDAR/build_examples.py, examples/ProtectedSpecies/build_examples.py).
"""
import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.dirname(HERE)

SHOWCASE = {
    "GulfOfMexico": {
        "SEDAR": ["RedSnapper", "Gag", "KingMackerel", "GulfMenhaden", "SpinyLobster"],
        "ProtectedSpecies": ["CommonBottlenoseDolphin", "KempsRidleySeaTurtle"],
    },
    "SouthAtlantic": {
        "SEDAR": ["RedSnapper", "BlackSeaBass", "Gag", "SpanishMackerel", "AtlanticMenhaden"],
        "ProtectedSpecies": ["CommonBottlenoseDolphin", "LoggerheadSeaTurtle", "WestIndianManatee"],
    },
    "Caribbean": {
        "SEDAR": ["SpinyLobster", "QueenConch", "StoplightParrotfish", "YellowtailSnapper", "RedHind"],
        "ProtectedSpecies": ["HawksbillSeaTurtle", "GreenSeaTurtle"],
    },
}

# Agent species added to a predator's Diet (by SpeciesLong) so modelled forage fish
# are eaten by modelled predators. Only applies where the predator has a Diet.
EXTRA_DIET = {"Common Bottlenose Dolphin": ["Gulf Menhaden", "Atlantic Menhaden"]}

OUTPUT_DAYS = 5
SIM_DAYS = 60
MODEL_DT = 720   # minutes; 12 h keeps the day/night alternation for DVM

def read(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.reader(f))

def write(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(header); w.writerows(rows)

def files_map(d):
    return {r[0]: r[1] for r in read(os.path.join(d, "files.csv"))[1:] if r}

def resolve(d, rel):
    return os.path.normpath(os.path.join(d, rel))

def union_rows(tables, key_cols=None):
    """Concatenate CSV tables (header, rows) with a union of columns, dropping
    duplicate rows."""
    header = []
    for h, _ in tables:
        header += [c for c in h if c not in header]
    seen, out = set(), []
    for h, rows in tables:
        for r in rows:
            row = dict(zip(h, r))
            full = tuple(row.get(c, "") for c in header)
            if full not in seen:
                seen.add(full); out.append(list(full))
    return header, out

def build(region, spec):
    out = os.path.join(HERE, region)
    os.makedirs(out, exist_ok=True)
    srcs = [os.path.join(EX, "SEDAR", region, s) for s in spec["SEDAR"]] + \
           [os.path.join(EX, "ProtectedSpecies", region, s) for s in spec["ProtectedSpecies"]]
    fms = [files_map(d) for d in srcs]
    rel = lambda p: os.path.relpath(p, out)

    # Resource web: a protected-species example that removes a resource group (its
    # own species) provides the web; otherwise the regional SEDAR web.
    web_src = next((d for d, fm in zip(srcs, fms) if fm["resource_trait"] == "resource_traits.csv"), srcs[0])
    web = files_map(web_src)
    resource_names = [r[0] for r in read(resolve(web_src, web["resource_trait"]))[1:] if r]

    # Traits: union of columns; Diet extended with modelled forage species.
    tables = [(read(resolve(d, fm["focal_trait"]))[0], read(resolve(d, fm["focal_trait"]))[1:]) for d, fm in zip(srcs, fms)]
    header, rows = union_rows(tables)
    names = [r[0] for r in rows]
    if "Diet" in header:
        k = header.index("Diet")
        for r in rows:
            extra = [n for n in EXTRA_DIET.get(r[0], []) if n in names]
            if r[k] and extra:
                r[k] = ";".join([r[k]] + extra)
    write(os.path.join(out, "traits.csv"), header, rows)

    def merged(key, filt=None):
        t = []
        for d, fm in zip(srcs, fms):
            if key in fm:
                rr = read(resolve(d, fm[key]))
                t.append((rr[0], [r for r in rr[1:] if r and (filt is None or filt(r))]))
        return union_rows(t)

    for key, name in (("focal_z_dist_day", "z_distributions_day.csv"), ("focal_z_dist_night", "z_distributions_night.csv"),
                      ("reproduction", "reproduction.csv"), ("recruitment_env", "recruitment_env.csv"),
                      ("fisheries", "fishery.csv"), ("fishery_closures", "fishery_closures.csv")):
        h, r = merged(key)
        write(os.path.join(out, name), h, r)
    keep = set(names) | set(resource_names)
    for key, name in (("envi_pref", "envi_pref.csv"), ("benthic_pref", "benthic_pref.csv")):
        h, r = merged(key, lambda row: row[0] in keep)
        write(os.path.join(out, name), h, r)

    # Ocean forcing paths are relative to the scenario directory.
    of = read(resolve(srcs[0], fms[0]["ocean_forcing"]))
    of_dir = os.path.dirname(resolve(srcs[0], fms[0]["ocean_forcing"]))
    write(os.path.join(out, "ocean_forcing.csv"), of[0],
          [[r[0], rel(os.path.join(of_dir, r[1]))] + r[2:] for r in of[1:] if r])

    # Parameters: from the first SEDAR example, set for a short multispecies demonstration run.
    p = read(resolve(srcs[0], fms[0]["params"]))
    pv = {r[0]: r for r in p[1:] if r}
    dt = MODEL_DT
    set_ = {"model_dt": dt, "numspec": len(rows), "numresource": len(resource_names), "nts": SIM_DAYS * 1440 // dt,
            "spinup": 0, "output_dt": OUTPUT_DAYS * 1440, "diet_output": "total", "mortality_budget": OUTPUT_DAYS,
            "spinup_biomass": "none", "advection": 1}
    prow = []
    for r in p[1:]:
        if r and r[0] in set_:
            r = [r[0], set_[r[0]]] + r[2:]
        prow.append(r)
    desc = {"diet_output": "Domain-wide diet matrix (predator x prey x size bins)",
            "nts": f"Number of time steps ({SIM_DAYS} days)", "spinup": "No spin-up (equilibrium start)",
            "output_dt": f"Minutes between outputs ({OUTPUT_DAYS} days)", "mortality_budget": f"Deaths by cause every {OUTPUT_DAYS} days",
            "spinup_biomass": "No biomass nudging"}
    for r in prow:
        if r and r[0] in desc:
            r[2] = desc[r[0]]
    write(os.path.join(out, "params.csv"), p[0], prow)

    fm0 = fms[0]
    files = [("scen_dir", f"examples/Showcase/{region}"), ("res_dir", "results"),
             ("focal_trait", "traits.csv"), ("focal_z_dist_night", "z_distributions_night.csv"),
             ("focal_z_dist_day", "z_distributions_day.csv"), ("params", "params.csv"), ("fisheries", "fishery.csv"),
             ("envi_pref", "envi_pref.csv"), ("reproduction", "reproduction.csv"), ("recruitment_env", "recruitment_env.csv"),
             ("ocean_forcing", "ocean_forcing.csv"), ("benthic_pref", "benthic_pref.csv"),
             ("fishery_closures", "fishery_closures.csv")]
    for key in ("grid", "benthic_raster", "fishery_zones", "structures"):
        if key in fm0:
            files.append((key, rel(resolve(srcs[0], fm0[key]))))
    for key in ("resource_trait", "resource_z_dist_day", "resource_z_dist_night", "growth_seasonality"):
        files.append((key, rel(resolve(web_src, web[key]))))
    write(os.path.join(out, "files.csv"), ["File", "Destination"], files)

    with open(os.path.join(out, "README.md"), "w") as f:
        f.write(f"# Multispecies showcase: {region}\n\n"
                "Generated by `examples/Showcase/build_showcase.py` from the single-species examples:\n\n"
                + "".join(f"- `{os.path.relpath(d, EX)}`\n" for d in srcs) +
                f"\nThese {len(rows)} species share the regional food web ({len(resource_names)} resource groups), "
                "prey on each other within their size windows and diets, and keep their own fisheries, closures "
                f"and bycatch fleets. {SIM_DAYS} days at {MODEL_DT // 60}-h steps from {pv['start_year'][1]}, outputs every {OUTPUT_DAYS} days, with the "
                "domain-wide diet matrix (`diet_output = total`).\n\n"
                "```bash\n"
                f"julia --project -t auto run_scenario.jl examples/Showcase/{region}\n"
                f"Rscript examples/Figures/make_figures.R\n"
                "```\n")
    print(region, len(rows), "species,", len(resource_names), "resource groups")

if __name__ == "__main__":
    for region, spec in SHOWCASE.items():
        build(region, spec)
