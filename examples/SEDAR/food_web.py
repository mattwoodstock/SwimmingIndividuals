"""Species-specific food webs for the SEDAR and protected-species examples.

Each example starts from its region's base web (examples/SEDAR/<Region>/data:
resource_traits.csv, z_pool_distributions_*.csv, growth_seasonality.csv,
resource_envi_pref.csv, resource_benthic_pref.csv) and applies the rules of the
species' guild (food_web_guilds.csv, the `guild` column of each species table):

  add          groups added from the regional library (food_web_library.csv), or a
               competitor group (a `competitor_set` name, built from the other
               assessed stocks of that set in the region, below);
  remove       base groups that make no sense for the species (e.g. the dolphin
               group in a dolphin example, so dolphins are not counted twice);
  overlaps     base groups that already contain the modelled stock: the stock's own
               biomass is taken out of them (at most 75% of the group), so it is not
               counted twice;
  competitor_set
               the stock's competitors: the other stocks of the same set in the region
               (e.g. vermilion, gray and lane snapper for Gulf red snapper) become one
               resource group whose biomass is the sum of their `biomass` values in
               species_table.csv (from their assessments), with sizes, depths,
               temperatures, habitat and natural mortality taken from their rows;
  diet         the `Diet` trait: the groups the species eats (names missing from a
               region are dropped; the Caribbean web names some groups differently).

The resulting files are written into the example folder, and a summary (prey,
predators, competitors, changes) is returned for the README.
"""
import csv
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))

# Caribbean base web names for the Gulf/South Atlantic group names used in the rules
ALIASES = {"Clupeids (Menhaden-Sardine)": ["Clupeids & Sardines"],
           "Jacks & Amberjack": ["Jacks & Barracuda"],
           "Coastal Sharks": ["Reef Sharks"]}

COMPETITOR_GROWTH = {"Reef Snappers & Sea Basses": 6, "Deep-water Groupers & Tilefishes": 3,
                     "Reef Invertivores": 6, "Mackerels & Cobia": 8}

STRUCTURE_TYPES = ("mud", "sand", "gravel", "hard_bottom", "coral_reef", "artificial_reef", "platform",
                   "seagrass", "mangrove")

def _read(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.reader(f))

def _dicts(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def _wcsv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(header); w.writerows(rows)

def _fnum(x):
    x = float(x)
    return str(int(x)) if x == int(x) and abs(x) < 1e9 else f"{x:.4g}"

def _split(s):
    return [x.strip() for x in (s or "").split(";") if x.strip()]

LIBRARY = {r["group"]: r for r in _dicts(os.path.join(HERE, "food_web_library.csv"))}
GUILDS = {r["guild"]: r for r in _dicts(os.path.join(HERE, "food_web_guilds.csv"))}

def resolve(name, names):
    """The base-web name for `name` in a region (or None)."""
    if name in names:
        return name
    for a in ALIASES.get(name, []):
        if a in names:
            return a
    return None

def short_code(name, taken):
    base = "".join(w[0] for w in name.replace("&", " ").replace("(", " ").split() if w[0].isalpha()).lower()[:4] or "grp"
    code, k = base, 2
    while code in taken:
        code, k = f"{base}{k}", k + 1
    taken.add(code)
    return code

class Web:
    """A regional base web being edited for one example."""

    def __init__(self, region):
        d = os.path.join(HERE, region, "data")
        self.region = region
        t = _read(os.path.join(d, "resource_traits.csv"))
        self.trait_h = t[0]
        self.traits = {r[0]: r for r in t[1:] if r}
        self.order = [r[0] for r in t[1:] if r]
        zd = _read(os.path.join(d, "z_pool_distributions_day.csv"))
        zn = _read(os.path.join(d, "z_pool_distributions_night.csv"))
        self.z_h = zd[0]
        self.zday = {r[0]: r for r in zd[1:] if r}
        self.znight = {r[0]: r for r in zn[1:] if r}
        gs = _read(os.path.join(d, "growth_seasonality.csv"))
        self.gs_h = gs[0]
        self.gs = {r[0]: r for r in gs[1:] if r}
        self.env_h = ["species", "variable", "pref_min", "opt_min", "opt_max", "pref_max"]
        self.env = [r for r in _read(os.path.join(d, "resource_envi_pref.csv"))[1:] if r]
        ben = _read(os.path.join(d, "resource_benthic_pref.csv"))
        self.ben_h = ben[0]
        self.ben = [r for r in ben[1:] if r]
        self.base = list(self.order)
        bi = self.trait_h.index("Biomass")
        self.base_biomass = {n: float(self.traits[n][bi]) for n in self.order}
        self.changes = []

    # -------------------------------------------------------------- editing
    def remove(self, name):
        n = resolve(name, self.order)
        if n is None:
            return
        self.order.remove(n)
        self.changes.append(f"removed {n}")

    def scale_out(self, name, stock_biomass, stock):
        n = resolve(name, self.order)
        if n is None:
            return
        row = self.traits[n]
        i = self.trait_h.index("Biomass")
        old = float(row[i])
        new = max(0.25 * self.base_biomass[n], old - float(stock_biomass))
        row = list(row); row[i] = _fnum(new); self.traits[n] = row
        self.changes.append(f"{n}: biomass {_fnum(old)} → {_fnum(new)} t/km² (the modelled {stock.lower()} taken out)")

    def _add_row(self, name, trait, zday, znight, env, ben, note):
        if name in self.order:
            return False
        self.order.append(name)
        self.traits[name] = [name] + [trait[h] for h in self.trait_h[1:]]
        taken = {r[1] for r in self.zday.values()}
        code = short_code(name, taken)
        self.zday[name] = [name, code, "Distribution"] + zday
        self.znight[name] = [name, code, "Distribution"] + znight
        self.gs[name] = [name] + ["1.0"] * (len(self.gs_h) - 1)
        self.env += [[name] + e for e in env]
        self.ben += [[{"species": name, "structure_type": t, "attraction": a, "prey_boost": b}.get(h, "")
                      for h in self.ben_h] for t, a, b in ben]
        self.changes.append(note)
        return True

    def add_library(self, name):
        g = LIBRARY.get(name)
        if g is None or self.region not in _split(g["regions"]):
            return False
        env = [v.split(":") for v in g["envi"].split("|") if v]
        ben = []
        for v in [x for x in g["benthic"].split("|") if x]:
            t, a, _f, b = (v.split(":") + ["", "", ""])[:4]
            ben.append((t, a, b))
        return self._add_row(name, g, g["z_day"].split(";"), g["z_night"].split(";"), env, ben,
                             f"added {name} (library)")

    def add_competitors(self, set_name, members, stock):
        """One resource group from the other assessed stocks of `set_name` in the region."""
        ms = [m for m in members if m["stock"] != stock]
        if not ms:
            return False
        B = sum(float(m["biomass"]) for m in ms)
        if B <= 0:
            return False
        mean = lambda k: sum(float(m[k]) for m in ms) / len(ms)
        wmean = lambda k: sum(float(m[k]) * float(m["biomass"]) for m in ms) / B
        trait = {"Min_Size": _fnum(min(0.1 * float(m["max_size"]) for m in ms)),
                 "Max_Size": _fnum(max(float(m["max_size"]) for m in ms)),
                 "Biomass": _fnum(B),
                 "LWR_a": f"{math.exp(sum(math.log(float(m['lwr_a'])) for m in ms) / len(ms)):.3g}",
                 "LWR_b": _fnum(round(mean("lwr_b"), 3)),
                 "Growth": _fnum(COMPETITOR_GROWTH.get(set_name, 5)),
                 "Z": _fnum(round(wmean("m"), 3)),
                 "Energy_density": _fnum(round(wmean("energy"))),
                 "Min_Prey": _fnum(round(mean("min_prey"), 4)), "Max_Prey": _fnum(round(mean("max_prey"), 3)),
                 "Daily_Ration": "0.03", "Handling_Time": "5"}
        lo, hi = wmean("dopt_lo"), wmean("dopt_hi")
        mu = [max(1, lo), max(2, (lo + hi) / 2), max(3, hi)]
        sg = [max(2, (hi - lo) / 4)] * 3
        z = [_fnum(round(x)) for x in mu + sg] + ["0.3", "0.4", "0.3"]
        tv = max({m["temp_var"] for m in ms}, key=lambda v: sum(m["temp_var"] == v for m in ms))
        env = [[tv, _fnum(min(float(m["tmin"]) for m in ms)), _fnum(round(mean("topt_lo"), 1)),
                _fnum(round(mean("topt_hi"), 1)), _fnum(max(float(m["tmax"]) for m in ms))],
               ["bathymetry", _fnum(min(float(m["dmin"]) for m in ms)), _fnum(round(mean("dopt_lo"))),
                _fnum(round(mean("dopt_hi"))), _fnum(max(float(m["dmax"]) for m in ms))]]
        hab = {}
        for m in ms:
            for item in [x for x in (m.get("hab_adult") or "").split("|") if x]:
                t, a = item.split(":")
                if t in STRUCTURE_TYPES:
                    hab[t] = max(hab.get(t, 0.0), float(a))
        ben = [(t, _fnum(a), "") for t, a in sorted(hab.items())]
        names = ", ".join(f"{m['stock'].lower()} ({_fnum(m['biomass'])})" for m in ms)
        return self._add_row(set_name, trait, z, z, env, ben,
                             f"added {set_name}: {names} t/km² (species_table.csv; total {_fnum(B)})")

    # -------------------------------------------------------------- output
    def write(self, d):
        """Write the example's resource files; returns files.csv entries."""
        _wcsv(os.path.join(d, "resource_traits.csv"), self.trait_h, [self.traits[n] for n in self.order])
        _wcsv(os.path.join(d, "z_pool_distributions_day.csv"), self.z_h, [self.zday[n] for n in self.order])
        _wcsv(os.path.join(d, "z_pool_distributions_night.csv"), self.z_h, [self.znight[n] for n in self.order])
        _wcsv(os.path.join(d, "growth_seasonality.csv"), self.gs_h, [self.gs[n] for n in self.order])
        return [("resource_trait", "resource_traits.csv"), ("resource_z_dist_day", "z_pool_distributions_day.csv"),
                ("resource_z_dist_night", "z_pool_distributions_night.csv"),
                ("growth_seasonality", "growth_seasonality.csv")]

    def env_rows(self):
        return [r for r in self.env if r[0] in self.order]

    def benthic_rows(self):
        return [r for r in self.ben if r[0] in self.order]

def build(region, s, name_key, guild, regional_stocks, d, min_prey, max_prey, length):
    """Edit the regional web for species row `s` (name in s[name_key]) of `guild`,
    write it to folder `d`, and return (files entries, web, diet, summary)."""
    g = GUILDS[guild]
    web = Web(region)
    stock = s[name_key]
    for r in _split(g["remove"]):
        web.remove(r)
    for r in _split(g["overlaps"]):
        web.scale_out(r, s.get("biomass") or 0, stock)
    comp_sets = {GUILDS[x["guild"]]["competitor_set"] for x in regional_stocks if x.get("guild")} - {""}
    def members(set_name):
        return [x for x in regional_stocks if GUILDS[x["guild"]]["competitor_set"] == set_name]
    if g["competitor_set"]:
        web.add_competitors(g["competitor_set"], members(g["competitor_set"]), stock)
    for a in _split(g["add"]):
        if a in comp_sets:
            web.add_competitors(a, members(a), stock)
        else:
            web.add_library(a)
    entries = web.write(d)

    diet = [n for n in (resolve(x, web.order) for x in _split(g["diet"])) if n]
    # Summary for the README: prey (the diet), the groups that can eat this species
    # (their prey-size window covers part of its length range) and competitors.
    tr = {n: dict(zip(web.trait_h, web.traits[n])) for n in web.order}
    def mean_size(t):
        lo, hi = float(t["Min_Size"]), float(t["Max_Size"])
        return math.sqrt(lo * hi)
    lo_len, hi_len = length
    predators = [n for n, t in tr.items()
                 if float(t["Max_Prey"]) > 0 and float(t["Min_Prey"]) * mean_size(t) <= hi_len
                 and float(t["Max_Prey"]) * float(t["Max_Size"]) >= lo_len]
    # groups that can take fish of at least a fifth of the maximum length
    big = [n for n in predators if float(tr[n]["Max_Prey"]) * float(tr[n]["Max_Size"]) >= 0.2 * hi_len]
    early = [n for n in predators if n not in big]
    competitors = [g["competitor_set"]] if g["competitor_set"] in web.order else []
    competitors += [n for n in (resolve(x, web.order) for x in _split(g["overlaps"])) if n]
    summary = {"prey": diet, "predators": big, "early_predators": early, "competitors": competitors, "changes": web.changes,
               "sources": g["sources"], "guild": guild}
    return entries, web, ";".join(diet), summary

def readme_section(summary, n_groups):
    out = ["## Food web\n\n",
           f"{n_groups} resource groups: the regional web, edited for this species (guild `{summary['guild']}` in "
           "`examples/SEDAR/food_web_guilds.csv`; library groups in `examples/SEDAR/food_web_library.csv`).\n\n",
           "| Role | Groups |\n|---|---|\n",
           f"| Prey (`Diet`) | {', '.join(summary['prey']) or 'any group in its prey-size window'} |\n",
           f"| Predators of juveniles and older (prey-size window reaches a fifth of the maximum length) | {', '.join(summary['predators']) or 'none'} |\n",
           f"| Predators of early life stages only | {', '.join(summary['early_predators']) or 'none'} |\n",
           f"| Competitors (groups holding the other stocks of its guild) | {', '.join(summary['competitors']) or 'shared prey only'} |\n\n",
           "Predators are listed by prey size alone; depth, temperature and habitat decide where they meet.\n\n"]
    if summary["changes"]:
        out.append("Changes to the regional web: " + "; ".join(summary["changes"]) + ".\n\n")
    out.append(f"**Diet sources.** {summary['sources']}. Library group values are order-of-magnitude estimates "
               "(see `examples/SEDAR/FOOD_WEBS.md`).\n\n")
    return "".join(out)

# ------------------------------------------------------------------ multispecies
# The resource groups an agent species would belong to if it were not modelled:
# a predator whose Diet names one of them may also eat that agent species.
AGENT_PREY_CLASS = {"lobster": ["Benthic Crustaceans"], "conch": ["Snails & Bivalves"],
                    "menhaden": ["Clupeids (Menhaden-Sardine)"],
                    "coastal_pelagic": ["Offshore Small Pelagics", "Clupeids (Menhaden-Sardine)"],
                    "cobia": ["Offshore Small Pelagics"]}
NOT_PREY = {"dolphin", "sperm_whale", "rices_whale", "benthic_turtle", "loggerhead", "green_turtle",
            "hawksbill", "leatherback", "manatee"}

def build_multi(region, species, regional_stocks, d):
    """One web for several modelled species (rows with "name", "guild" and, for
    assessed stocks, "biomass"). Competitor groups leave out every modelled stock,
    and base groups lose the biomass of every modelled stock they contain.
    Returns (files entries, web, {name: Diet})."""
    web = Web(region)
    modelled = {s["name"] for s in species}
    comp_sets = {GUILDS[x["guild"]]["competitor_set"] for x in regional_stocks if x.get("guild")} - {""}
    def members(set_name):
        return [x for x in regional_stocks
                if GUILDS[x["guild"]]["competitor_set"] == set_name and x["stock"] not in modelled]
    for s in species:
        g = GUILDS[s["guild"]]
        for r in _split(g["remove"]):
            web.remove(r)
        for r in _split(g["overlaps"]):
            web.scale_out(r, s.get("biomass") or 0, s["name"])
        sets = ([g["competitor_set"]] if g["competitor_set"] else []) + [a for a in _split(g["add"]) if a in comp_sets]
        for c in sets:
            web.add_competitors(c, members(c), None)
        for a in _split(g["add"]):
            if a not in comp_sets:
                web.add_library(a)
    entries = web.write(d)
    diets = {}
    for s in species:
        g = GUILDS[s["guild"]]
        wanted = _split(g["diet"])
        diet = [n for n in (resolve(x, web.order) for x in wanted) if n]
        if diet:   # modelled species that belong to a group in this diet
            for o in species:
                if o["name"] == s["name"] or o["guild"] in NOT_PREY:
                    continue
                cls = AGENT_PREY_CLASS.get(o["guild"], ["Demersal Forage Fishes"])
                if any(resolve(c, web.order) in diet for c in cls):
                    diet.append(o["name"])
        diets[s["name"]] = ";".join(diet)
    return entries, web, diets
