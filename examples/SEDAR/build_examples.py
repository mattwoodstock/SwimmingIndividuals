#!/usr/bin/env python3
"""
Generates one SwimmingIndividuals example per SEDAR-assessed stock from
species_table.csv:

    examples/SEDAR/<Region>/<Stock>/       files.csv + species inputs + calibration/
    examples/SEDAR/<Region>/data/          shared grid, bathymetry, habitat, zones,
                                           ocean forcing (downloaded on demand) and the
                                           regional food web (resource groups)

Each stock is the only agent species; prey, competitors and predators are the
region's resource groups. Every stock in a region shares the same environment
and habitat, so results are comparable across stocks.

species_table.csv is the single source of the life-history values. Growth,
length-weight, maturity, natural mortality, maximum age and spawning season come
from the cited SEDAR assessment reports where they report them, and otherwise
from FishBase/SeaLifeBase regional records (the `sources` column says which, per
stock; SOURCES.md explains the conversions). Behavioural, habitat, depth,
temperature and early-life values are literature-based approximations. Re-run
this script after editing the table:

    python3 examples/SEDAR/build_examples.py
"""
import csv, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.dirname(HERE)
REGIONS = ("GulfOfMexico", "SouthAtlantic", "Caribbean")
REGION_NAME = {"GulfOfMexico": "Gulf of Mexico (Gulf of America)", "SouthAtlantic": "US South Atlantic",
               "Caribbean": "Eastern Caribbean (US Caribbean: Puerto Rico & USVI)"}
COUNCIL = {"GulfOfMexico": "GMFMC", "SouthAtlantic": "SAFMC", "Caribbean": "CFMC"}
STRUCTURE = {"hard_bottom", "coral_reef", "artificial_reef", "platform", "gravel", "mangrove", "seagrass"}
YEARS = (2014, 2023)

def folder(name):
    return re.sub(r"[^A-Za-z0-9]", "", name.title())

def wcsv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(header); w.writerows(rows)

def read(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.reader(f))

def fnum(x):
    x = float(x)
    return str(int(x)) if x == int(x) and abs(x) < 1e9 else f"{x:.6g}"

# ------------------------------------------------------------------ regional food web
def shared_web(region):
    """Resource groups shared by every stock of a region, read from <Region>/data/:
    resource_traits.csv (+ z_pool / growth_seasonality files), resource_envi_pref.csv
    and resource_benthic_pref.csv."""
    d = os.path.join(HERE, region, "data")
    res = [r[0] for r in read(os.path.join(d, "resource_traits.csv"))[1:]]
    env = [r for r in read(os.path.join(d, "resource_envi_pref.csv"))[1:] if r and r[0] in res]
    ben_all = read(os.path.join(d, "resource_benthic_pref.csv"))
    ben = [r for r in ben_all[1:] if r and r[0] in res]
    return res, env, ben, ben_all[0]

# ------------------------------------------------------------------ species files
TRAIT_COLS = ["SpeciesLong", "SpeciesShort", "Type", "Taxa", "MR_type", "Biomass", "Min_Size", "Max_Size", "Max_Age",
              "LWR_a", "LWR_b", "Swim_velo", "Surface_Interval", "Dive_Interval", "Dive_Min_Day", "Dive_Max_Day",
              "Dive_Min_Night", "Dive_Max_Night", "Min_Prey", "Max_Prey", "Energy_density", "Handling_Time",
              "Max_Stomach_a", "Max_Stomach_b", "Sex_Ratio", "Larval_Size", "Larval_Duration", "Hatch_Survival",
              "School_Size", "L_mat", "Resp_a", "Resp_b", "Resp_q", "Activity_Mult", "M", "Move_Max_km_day",
              "Z_Reference", "Advection", "Re50", "Re_slope", "Larval_Depth", "Forage_In_Transit",
              "Env_Limited_Migration", "Temp_Min", "Temp_Max", "O2_Min", "Prey_Tracking", "Linf", "K", "t0"]

def extra_traits(s):
    """Optional traits from the `extra_traits` column: Key=Value pairs separated by ';'.
    A value may itself contain ';' (habitat lists), so a token without '=' is appended
    to the previous value."""
    out = {}
    last = None
    for tok in (s.get("extra_traits") or "").split(";"):
        tok = tok.strip()
        if not tok:
            continue
        if "=" in tok:
            k, v = tok.split("=", 1); out[k.strip()] = v.strip(); last = k.strip()
        elif last:
            out[last] += ";" + tok
    return out

def traits_row(s):
    shark = s["group"] == "HMS shark"; benthic = s["mode"] == "benthic"; pelagic = s["mode"] == "pelagic"
    larval = float(s["larval_size"])
    ra, rb, rq = (s.get("resp") or "0.6;-0.25;0.069").split(";")
    return [s["stock"], s["short"], "non_mig", 1, int(s.get("mr_type") or 1), s["biomass"], fnum(max(larval, 1.0)), s["max_size"], s["max_age"],
            s["lwr_a"], s["lwr_b"], s["swim"], 0, 0, 0, 0, 0, 0, s["min_prey"], s["max_prey"], s["energy"],
            0.1, 0.25, 0.67, 0.5, fnum(larval), s["pld"], 0.5 if shark else 0.01, s["school"], s["lmat"],
            ra, rb, rq, 1.2 if benthic else (1.8 if pelagic else 1.5), s["m"], s["move_km"],
            "surface" if pelagic else "bottom", 0 if shark else 1, 300, 2, s["larval_depth"], 1, 1,
            s["tmin"], s["tmax"], s["o2min"], 0, s["linf"], s["k"], s["t0"]]

def zdist_row(s):
    if s["mode"] == "pelagic":
        lo, hi = float(s["dopt_lo"]), float(s["dopt_hi"])
        mu = [max(1, lo + 0.1 * (hi - lo)), (lo + hi) / 2, hi]; sg = [max(2, (hi - lo) / 6)] * 3
        return [s["stock"], s["short"], "Distribution"] + [fnum(x) for x in mu + sg] + [0.4, 0.4, 0.2]
    if s["mode"] == "benthic":
        return [s["stock"], s["short"], "HeightAboveBottom", 0.1, 0.3, 0.5, 0.1, 0.2, 0.3, 0.6, 0.3, 0.1]
    return [s["stock"], s["short"], "HeightAboveBottom", 1, 5, 15, 1, 3, 6, 0.5, 0.35, 0.15]

def envi_rows(s):
    t = [s["stock"], s["temp_var"], s["tmin"], s["topt_lo"], s["topt_hi"], s["tmax"]]
    d = [s["stock"], "bathymetry", s["dmin"], s["dopt_lo"], s["dopt_hi"], s["dmax"]]
    rows = [t, d]
    if s["mode"] != "pelagic":
        rows.append([s["stock"], "o2-bottom", fnum(float(s["o2min"]) * 0.75), s["o2min"], 100, 101])
    return rows

def benthic_rows(s, header):
    out = []
    juv = float(s["juv_len"]) if s["juv_len"] else 0.0
    def parse(txt):
        return [tuple(x.split(":")) for x in txt.split("|") if x]
    blocks = []
    if juv > 0 and s["hab_juv"]:
        blocks.append((parse(s["hab_juv"]), 0, juv))
    if s["hab_adult"]:
        blocks.append((parse(s["hab_adult"]), juv if juv > 0 else 0, 100000))
    for prefs, lo, hi in blocks:
        for typ, att in prefs:
            row = {"species": s["stock"], "structure_type": typ, "attraction": att, "min_length": fnum(lo), "max_length": fnum(hi)}
            if typ in STRUCTURE and float(att) >= 3:
                row.update(fidelity="0.95" if s["mode"] != "benthic" else "0.99", refuge="0.5",
                           height_band_m="30" if s["mode"] == "demersal" else "2")
            out.append([row.get(h, "") for h in header])
    return out

FISH_H = ["FisheryName", "Species", "Role", "SelectivityType", "L50", "Slope", "L50_2", "Slope_2", "Quota", "StartDay",
          "EndDay", "XMin", "XMax", "YMin", "YMax", "ZMin", "ZMax", "SlotMin", "SlotMax", "BagLimit", "NVessel",
          "QuotaMode", "HarvestRate", "QuotaMin", "QuotaMax", "Blim", "Bthr", "DiscardMort_a", "DiscardMort_b", "Encounter"]

def fishery_rows(s, grid):
    x0, x1, y0, y1 = grid
    lim = float(s["size_limit"] or 0); lmat = float(s["lmat"]); F = float(s["f_target"])
    l50 = 0.8 * (lim if lim > 0 else lmat)
    dm = {"demersal": (0.10, 0.003), "pelagic": (0.10, 0.0), "benthic": (0.05, 0.0)}[s["mode"]]
    if s["group"] == "HMS shark": dm = (0.20, 0.0)
    zmax = fnum(min(float(s["dmax"]), 600))
    rows = []
    if F <= 0:   # prohibited / bycatch only: everything released, discard mortality applies
        rows.append([f"{s['short']}_Bycatch", s["stock"], "target", "logistic", fnum(l50 or lmat), 0.03, 0, 0, 1e6, 0, 365,
                     x0, x1, y0, y1, 0, zmax, 100000, 100000, 0, 1000, "fixed", 0, 0, 0, 0, 0, dm[0], dm[1],
                     f"{0.03 / (365 * dm[0]):.3g}"])  # release mortality of about 0.03 per year
        return rows
    # Encounter is a DAILY probability that a selected school meets the fleet. A
    # commercial encounter removes the school, so F * share / 365 per fleet gives an
    # annual fishing mortality near F (the default of 1 meant daily encounters with
    # every school: the whole quota landed in early January and undersized fish
    # suffered release mortality every day).
    for name, share, bag in (("Commercial", 0.5, 100000), ("Recreational", 0.5, 2)):
        enc = f"{F * share / 365:.3g}"
        rows.append([f"{s['short']}_{name}", s["stock"], "target", "logistic", fnum(l50), 0.03, 0, 0, 1, 0, 365,
                     x0, x1, y0, y1, 0, zmax, fnum(lim), 100000, bag, 300 if name == "Commercial" else 5000, "rate",
                     fnum(F * share), 0, 0, 0, 0, dm[0], dm[1], enc])
    return rows

def closures(region, s):
    reef = s["mode"] != "pelagic"
    if region == "GulfOfMexico":
        rows = [["*", "flower_garden_banks", "closed", "", "", ""], ["*", "tortugas_reserves", "closed", "", "", ""]]
        if reef:
            rows += [["*", "madison_swanson", "closed", "", "", "11;12;1;2;3;4"],
                     ["*", "steamboat_lumps", "closed", "", "", "11;12;1;2;3;4"],
                     ["*", "the_edge", "closed", "", "", "11;12;1;2;3;4"],
                     ["*", "pulley_ridge_hapc", "closed", "", "", ""]]
        return rows
    if region == "SouthAtlantic":
        rows = [["*", "oculina_hapc", "closed", "", "", ""]]
        if reef:
            rows += [["*", "deepwater_mpas", "closed", "", "", ""], ["*", "spawning_smzs", "closed", "", "", "5;6;7;8;9;10"]]
        return rows
    return [["*", "us_eez", "only", "", "", ""], ["*", "hind_bank_mcd", "closed", "", "", ""],
            ["*", "bajo_de_sico", "closed", "", "", "12;1;2"], ["*", "abrir_la_sierra", "closed", "", "", "12;1;2"],
            ["*", "tourmaline_bank", "closed", "", "", "12;1;2"], ["*", "grammanik_bank", "closed", "", "", "2;3;4"],
            ["*", "lang_bank", "closed", "", "", "12;1;2"]]

def params_rows():
    return [("numspec", 1, "Number of modeled (agent) species"), ("numresource", None, "Number of resource groups"),
            ("nts", 14608 + 1460, f"Number of time steps (1-year spin-up + {YEARS[0]}-{YEARS[1]} at 6 h)"), ("spinup", 525600, "Minutes of spin-up before outputs are saved (1 year)"),
            ("model_dt", 360, "Minutes per time step"), ("n_iter", 1, "Number of replicate runs"),
            ("output_size_bins", 10, "Size bins for population outputs"), ("output_dt", 43200, "Minutes between outputs (30 days)"),
            ("num_foraging_attempts", 20, "Foraging attempts per step"), ("plt_diags", 0, "1 = write diagnostic maps"),
            ("start_year", YEARS[0], "Calendar year the simulation begins"), ("start_month", 1, "Start month"),
            ("start_day", 1, "Start day"), ("seed", YEARS[0], "RNG seed"), ("merge_every", 4, "Merge similar agents every N steps"),
            ("advection", 1, "Currents displace agents (Reynolds-number weighted)"),
            ("migration_perception", 1, "Perception during DVM/dives per species traits"),
            ("ocean_time_interp", "linear", "Blend monthly forcing records linearly"),
            ("init_population", "equilibrium", "Start from the stable age/size structure (Linf, K, t0, M)"),
            ("starvation", "graded", "Exhausted reserves kill part of a school, not all of it"),
            ("natural_mortality", "residual", "Apply only the part of M not simulated as predation/starvation"),
            ("spinup_biomass", "nudge", "Hold biomass at the trait Biomass during the spin-up"),
            ("spinup_nudge_days", 30, "Days between spin-up rescalings"),
            ("diet_output", "none", "Spatial diet matrix (22 GB on the Gulf grid at 10 bins); 'spatial' to record"),
            ("mortality_budget", 30, "Write MortalityBudget.csv (deaths by cause) every N days; 0 = off")]

def calibration(s, d, region):
    c = os.path.join(d, "calibration"); os.makedirs(os.path.join(c, "data"), exist_ok=True)
    import math
    L, K, t0 = float(s["linf"]), float(s["k"]), float(s["t0"]); amax = int(float(s["max_age"]))
    ages = [a for a in range(1, min(amax, 25) + 1)]
    wcsv(os.path.join(c, "data", "length_at_age.csv"), ["age", "mean_length", "sd"],
         [[a, round(L * (1 - math.exp(-K * (a - t0)))), round(0.12 * L * (1 - math.exp(-K * (a - t0))))] for a in ages])
    lm = float(s["lmat"]); step = max(10, round(lm / 6 / 10) * 10)
    bins = [lm - 3 * step + i * step for i in range(7)]
    wcsv(os.path.join(c, "data", "maturity.csv"), ["length_lower", "length_upper", "prop_mature", "n"],
         [[fnum(max(b, 0)), fnum(b + step), round(1 / (1 + math.exp(-4 / step * (b + step / 2 - lm))), 3), 40] for b in bins])
    wcsv(os.path.join(c, "data", "natural_mortality.csv"), ["value", "sd"], [[s["m"], fnum(max(0.03, 0.3 * float(s["m"])))]])
    wcsv(os.path.join(c, "data", "max_age.csv"), ["value", "sd"], [[fnum(0.7 * amax), fnum(max(2, 0.15 * amax))]])
    with open(os.path.join(c, "calibration.csv"), "w") as f:
        f.write("key,value\n")
        f.write(f"scenario,examples/SEDAR/{region}/{folder(s['stock'])}/files.csv\nparameters,parameters.csv\ntargets,targets.csv\n"
                "output_dir,results\nn_particles,48\nn_generations,6\nalpha,0.5\nmin_acceptance,0.02\nepsilon_target,0\n"
                "replicates,1\nnts_schedule,2920;4380;5840\nstart_year,2014\noutput_dt,43200\nbackend,local\nworkers,4\n"
                "threads,2\ngpus,\nslurm_template,../../../slurm_template.sh\nslurm_poll_seconds,60\nemulator,1\nemulator_pmin,0.05\n"
                "emulator_max_points,600\nkeep_outputs,0\nseed,42\nmax_simulations,3000\n")
    st = s["stock"]; M = float(s["m"])
    p = [[f"traits:{st}:M", "M_background", "lognormal", f"{math.log(M):.3f}", 0.4, fnum(M / 4), fnum(min(2.5, M * 4)), 1],
         [f"traits:{st}:Hatch_Survival", "hatch_survival", "loguniform", 0.001 if s["group"] != "HMS shark" else 0.1,
          0.1 if s["group"] != "HMS shark" else 0.9, "", "", 1],
         [f"traits:{st}:Activity_Mult", "activity_mult", "uniform", 1.0, 2.5, "", "", 0]]
    if s["hab_adult"]:
        top = sorted((x.split(":") for x in s["hab_adult"].split("|")), key=lambda t: -float(t[1]))[0]
        a = float(top[1])
        p.append([f"benthic_pref:species={st}&structure_type={top[0]}&min_length={fnum(float(s['juv_len'] or 0))}:attraction",
                  f"{top[0]}_attraction", "loguniform", fnum(a / 5), fnum(a * 5), "", "", 1])
    wcsv(os.path.join(c, "parameters.csv"), ["address", "name", "prior", "p1", "p2", "lower", "upper", "log_scale"], p)
    wcsv(os.path.join(c, "targets.csv"), ["name", "type", "species", "fishery", "data", "weight", "options", "enabled"],
         [["growth", "length_at_age", st, "", "data/length_at_age.csv", 2, "", 1],
          ["maturity", "maturity", st, "", "data/maturity.csv", 1, "", 1],
          ["natural_mortality", "natural_mortality", st, "", "data/natural_mortality.csv", 1, "", 1],
          ["max_age", "max_age", st, "", "data/max_age.csv", 0.5, "", 1],
          ["survey_index", "index", st, "", "data/index.csv", 2, "metric=abundance", 0],
          ["landings", "landings", "", f"{s['short']}_Commercial;{s['short']}_Recreational", "data/landings.csv", 1, "", 0],
          ["length_comp", "length_comp", st, "", "data/length_comp.csv", 1, f"sel_l50={fnum(0.8 * float(s['size_limit'] or s['lmat']))};n_eff=100", 0]])
    with open(os.path.join(c, "README.md"), "w") as f:
        f.write(f"# Calibration: {st} ({REGION_NAME[region]})\n\n"
                f"Life-history targets (`data/*.csv`) are generated from the values in "
                f"`examples/SEDAR/species_table.csv` (von Bertalanffy L∞ = {s['linf']} mm {s['basis']}, K = {s['k']}, "
                f"t₀ = {s['t0']}; L50 = {s['lmat']} mm; M = {s['m']} yr⁻¹; maximum age {s['max_age']} y; "
                f"sources: {s['sources']}). Replace them with the age, length and maturity data of {s['assessment']} "
                "where you have them.\n\n"
                "The time-series targets (`index`, `landings`, `length_comp`) are disabled until you add the "
                "assessment's survey indices, landings and length compositions as `data/index.csv`, `data/landings.csv` "
                "and `data/length_comp.csv` (column layouts in docs/components/calibration.md). "
                "To test identifiability first, write synthetic versions of these files from a run at known "
                "parameter values (a twin experiment) and switch them on:\n\n"
                "```bash\n"
                f"julia --project examples/SEDAR/make_synthetic_targets.jl examples/SEDAR/{region}/{folder(st)}/calibration/calibration.csv --enable\n"
                "```\n\n"
                "Check one run, then calibrate (set `backend` in `calibration.csv` to `serial`, `local` or `slurm`; "
                "the SLURM job template is `examples/SEDAR/slurm_template.sh`):\n\n"
                "```bash\n"
                f"julia run_calibration.jl examples/SEDAR/{region}/{folder(st)}/calibration/calibration.csv --check\n"
                f"julia run_calibration.jl examples/SEDAR/{region}/{folder(st)}/calibration/calibration.csv\n"
                "```\n")

def joint_text(s, region):
    """Paragraph for stocks assessed as one unit for both the Gulf and South Atlantic councils."""
    if not s.get("joint_with"):
        return ""
    other_region, other_stock = s["joint_with"].split("/")
    share = float(s["stock_share"])
    return (f"**Jointly assessed stock.** {s['assessment']} assesses {s['stock'].lower()} as one stock for the "
            f"Gulf and South Atlantic councils. This example models the {REGION_NAME[region]} part "
            f"({share:.0%} of the stock; see Sources for how the share was set). Its `Biomass` "
            f"({s['biomass']} t/km² over this domain) is that share of the stock biomass, so the two examples "
            f"add up to the whole stock. The {REGION_NAME[other_region]} part is "
            f"[`../../{other_region}/{folder(other_stock)}`](../../{other_region}/{folder(other_stock)}). "
            "Life history is the same in both; habitat, closures and fishery zones are regional.\n\n")

def readme(s, d, region):
    with open(os.path.join(d, "README.md"), "w") as f:
        council = COUNCIL[region]
        if s.get("joint_with"):
            council = "GMFMC and SAFMC"
        if s["group"] in ("HMS shark", "interstate"):
            council = "NOAA HMS" if s["group"] == "HMS shark" else "interstate / council"
        f.write(f"# {s['stock']} (*{s['scientific']}*) — {REGION_NAME[region]}\n\n"
                f"Stock assessment: **{s['assessment']}** ({council}). "
                f"Group: {s['group']}.\n\n" + joint_text(s, region) +
                "| Input | Value |\n|---|---|\n"
                f"| Maximum size / age | {s['max_size']} mm {s['basis']} / {s['max_age']} y |\n"
                f"| Growth (VB) | L∞ {s['linf']} mm, K {s['k']} yr⁻¹, t₀ {s['t0']} |\n"
                f"| Length–weight | W(g) = {s['lwr_a']} · L(cm)^{s['lwr_b']} |\n"
                f"| Maturity L50 / M | {s['lmat']} mm / {s['m']} yr⁻¹ |\n"
                f"| Depth (optimum) | {s['dmin']}–{s['dmax']} m ({s['dopt_lo']}–{s['dopt_hi']}) |\n"
                f"| Temperature (optimum; `{s['temp_var']}`) | {s['tmin']}–{s['tmax']} °C ({s['topt_lo']}–{s['topt_hi']}) |\n"
                f"| Spawning (Jan–Dec) | {s['spawn'].replace(';', ' ')} |\n"
                f"| Early life | {s['larval_size']} mm, {s['pld']} d, drift depth {s['larval_depth']} m |\n"
                f"| Habitat (juvenile < {s['juv_len'] or '-'} mm) | {s['hab_juv'] or 'none'} |\n"
                f"| Habitat (adult) | {s['hab_adult'] or 'none (pelagic: no habitat preference)'} |\n"
                f"| Fisheries | {'commercial + recreational, harvest rate F = ' + s['f_target'] + ' yr⁻¹, minimum size ' + (s['size_limit'] or 'none') + ' mm' if float(s['f_target']) > 0 else 'retention prohibited: bycatch with release mortality only'} |\n\n"
                f"**Sources.** {s['sources']}. Depth, temperature, habitat, early-life, movement and fishery "
                "values are literature-based approximations (see `examples/SEDAR/SOURCES.md`). Check them against "
                f"{s['assessment']} before research use (edit `examples/SEDAR/species_table.csv` and re-run "
                "`python3 examples/SEDAR/build_examples.py`).\n\n"
                f"The environment, habitat, fishery zones and food web are shared by every {region} stock "
                f"(`../data/`). Ocean forcing (NOAA CEFI MOM6, {YEARS[0]}–{YEARS[1]}) is downloaded automatically on first run.\n\n"
                "```bash\n"
                f"julia run_scenario.jl examples/SEDAR/{region}/{folder(s['stock'])}\n"
                "```\n")

def main():
    rows = list(csv.DictReader(open(os.path.join(HERE, "species_table.csv"), encoding="utf-8")))
    index = {}
    for region in REGIONS:
        data = os.path.join(HERE, region, "data")
        g = {r[0]: r[1] for r in read(os.path.join(data, "grid.csv"))[1:]}
        bounds = (g["xllcorner"], g["xurcorner"], g["yllcorner"], g["yulcorner"])
        res, renv, rben, ben_h = shared_web(region)
        for s in [r for r in rows if r["region"] == region]:
            d = os.path.join(HERE, region, folder(s["stock"]))
            os.makedirs(d, exist_ok=True)
            ex = extra_traits(s)
            wcsv(os.path.join(d, "traits.csv"), TRAIT_COLS + list(ex), [traits_row(s) + list(ex.values())])
            zh = ["SpeciesLong", "SpeciesShort", "Type", "mu1", "mu2", "mu3", "sigma1", "sigma2", "sigma3", "lambda1", "lambda2", "lambda3"]
            wcsv(os.path.join(d, "z_distributions_day.csv"), zh, [zdist_row(s)])
            wcsv(os.path.join(d, "z_distributions_night.csv"), zh, [zdist_row(s)])
            wcsv(os.path.join(d, "envi_pref.csv"), ["species", "variable", "pref_min", "opt_min", "opt_max", "pref_max"],
                 envi_rows(s) + renv)
            wcsv(os.path.join(d, "benthic_pref.csv"), ben_h, benthic_rows(s, ben_h) + rben)
            wcsv(os.path.join(d, "reproduction.csv"), ["Species", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug",
                                                         "Sep", "Oct", "Nov", "Dec"], [[s["stock"]] + s["spawn"].split(";")])
            topt = (float(s["topt_lo"]) + float(s["topt_hi"])) / 2
            wcsv(os.path.join(d, "recruitment_env.csv"), ["Species", "T_opt", "T_sd", "sigma_R", "dd_halfsat"],
                 [[s["stock"], fnum(topt), 3, 0.6, ""]])
            wcsv(os.path.join(d, "fishery.csv"), FISH_H, fishery_rows(s, bounds))
            wcsv(os.path.join(d, "fishery_closures.csv"), ["fishery", "zone", "rule", "start_date", "end_date", "months"],
                 closures(region, s))
            wcsv(os.path.join(d, "params.csv"), ["Name", "Value", "Description"],
                 [(n, len(res) if v is None else v, desc) for n, v, desc in params_rows()])
            files = [("scen_dir", f"examples/SEDAR/{region}/{folder(s['stock'])}"), ("res_dir", "results/baseline"),
                     ("focal_trait", "traits.csv"), ("resource_trait", "../data/resource_traits.csv"),
                     ("focal_z_dist_night", "z_distributions_night.csv"), ("focal_z_dist_day", "z_distributions_day.csv"),
                     ("grid", "../data/grid.csv"), ("params", "params.csv"),
                     ("resource_z_dist_night", "../data/z_pool_distributions_night.csv"),
                     ("resource_z_dist_day", "../data/z_pool_distributions_day.csv"),
                     ("fisheries", "fishery.csv"), ("envi_pref", "envi_pref.csv"), ("reproduction", "reproduction.csv"),
                     ("growth_seasonality", "../data/growth_seasonality.csv"), ("recruitment_env", "recruitment_env.csv"),
                     ("ocean_forcing", "../data/ocean_forcing.csv"), ("benthic_raster", "../data/benthic_habitat.nc"),
                     ("benthic_pref", "benthic_pref.csv"), ("fishery_zones", "../data/fishery_zones.nc"),
                     ("fishery_closures", "fishery_closures.csv")]
            if region == "GulfOfMexico":
                files.append(("structures", "../data/structures.csv"))
            wcsv(os.path.join(d, "files.csv"), ["File", "Destination"], files)
            calibration(s, d, region)
            readme(s, d, region)
            index.setdefault(region, []).append(s)
    # region index
    with open(os.path.join(HERE, "STOCKS.md"), "w") as f:
        f.write("# SEDAR stock examples\n\nGenerated by `build_examples.py` from `species_table.csv`.\n\n"
                "Stocks assessed as one unit for the Gulf and South Atlantic councils have an example in each region. "
                "Each example holds that region's share of the stock biomass (`stock_share` in the table).\n\n")
        for region, ss in index.items():
            f.write(f"## {REGION_NAME[region]}\n\n| Stock | Folder | Assessment | Group |\n|---|---|---|---|\n")
            for s in ss:
                j = f" (joint with `{s['joint_with'].split('/')[0]}`, {float(s['stock_share']):.0%} of the stock here)" if s.get("joint_with") else ""
                f.write(f"| {s['stock']} (*{s['scientific']}*) | `{region}/{folder(s['stock'])}` | {s['assessment']}{j} | {s['group']} |\n")
            f.write("\n")
    print({k: len(v) for k, v in index.items()})

if __name__ == "__main__":
    main()
