"""Deep factorial analysis of exp007/009/010/011 from their full training logs.

2x2 design:  smart-combat {off,on} x forest-assist {off,on}
  exp007 = off/off (control)   exp010 = off/on (forest only)
  exp011 = on/off (combat only) exp009 = on/on  (both)

Parses every dashboard line + every per-cohort 'now:' spread to measure:
  - Brock consistency: % of updates with >=1 badge (how reliably it beats Brock)
  - maxop ceiling (Brock's Geodude=12, Onix=14; >14 = beyond-gym foe)
  - FOREST CROSSING: of envs that SPAWNED in the Viridian Forest, what % end up at
    Pewter City/Gym (crossed) vs still stuck in the Forest -> the forest_assist test
  - North-Gate cohort forward vs backtrack
  - end-state team/health metrics
"""
import re, glob, os, numpy as np

RUNS = {
    "exp007 control (off/off)":   "logs/exp007.log",
    "exp011 combat-only (on/off)":"logs/exp011.log",
    "exp010 forest-only (off/on)":"logs/exp010.log",
    "exp009 both (on/on)":        "logs/exp009.log",
}
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def num(pat, s, d=np.nan):
    m = re.search(pat, s)
    return float(m.group(1)) if m else d

def analyze(path):
    txt = open(os.path.join(REPO, path), encoding="utf-8", errors="ignore").read().splitlines()
    dash, cohorts = [], []
    cur_update = None
    for ln in txt:
        if ln.startswith("upd "):
            d = dict(
                upd=num(r"upd\s+(\d+)", ln), step=num(r"step ([\d,]+)", ln.replace(",", "")),
                badges=num(r"badges (\d+)", ln), maxop=num(r"maxop (\d+)", ln),
                maps=num(r"maps (\d+)", ln), party=num(r"party ([\d.]+)", ln),
                lvlsum=num(r"lvlsum (\d+)", ln), hp=num(r"hp (\d+)%", ln),
                ko=num(r"KO ([\d.]+)", ln), ent=num(r"ent ([\d.]+)", ln),
                win=num(r"win_rew\s+(-?[\d.]+)", ln),
            )
            dash.append(d); cur_update = d
        elif "] n=" in ln and "now:" in ln:
            name = re.search(r"\[([^\]]+)\]", ln).group(1).strip()
            n = int(num(r"n=(\d+)", ln, 0))
            now = ln.split("now:", 1)[1]
            # parse 'AreaxN' tokens
            spread = {a.strip(): int(c) for a, c in re.findall(r"([A-Za-z0-9 .'()/-]+?)x(\d+)", now)}
            cohorts.append((name, n, spread))
    return dash, cohorts

def pewter_share(cohorts, origin):
    """Across all snapshots of a cohort, fraction of its envs sitting at Pewter City/Gym/Center."""
    tot = pew = 0
    for name, n, spread in cohorts:
        if name != origin:
            continue
        for area, c in spread.items():
            tot += c
            if area.startswith("Pewter") or area == "Museum 1F" or area == "Museum 2F":
                pew += c
    return pew, tot

print(f"{'RUN':28s} {'badge%':>7} {'maxop':>6} {'lvlsum':>7} {'party':>6} {'hp%':>5} {'KO':>5} {'ent':>6} {'win':>6}")
print("-" * 88)
store = {}
for label, path in RUNS.items():
    dash, cohorts = analyze(path)
    store[label] = (dash, cohorts)
    badges = np.array([d["badges"] for d in dash])
    # use 2nd half (converged) for steady-state stats
    h = dash[len(dash)//2:]
    badge_pct = 100 * np.nanmean([d["badges"] >= 1 for d in h])
    maxop = max(d["maxop"] for d in dash)
    lvl = np.nanmean([d["lvlsum"] for d in h])
    party = np.nanmean([d["party"] for d in h])
    hp = np.nanmean([d["hp"] for d in h])
    ko = np.nanmean([d["ko"] for d in h])
    ent = np.nanmean([d["ent"] for d in h])
    win = np.nanmean([d["win"] for d in h])
    print(f"{label:28s} {badge_pct:6.0f}% {maxop:6.0f} {lvl:7.0f} {party:6.2f} {hp:5.0f} {ko:5.2f} {ent:6.3f} {win:6.1f}")

print("\n=== FOREST CROSSING (envs that SPAWNED in Viridian Forest -> % reaching Pewter) ===")
print(f"{'RUN':28s} {'Forest->Pewter':>16} {'NorthGate->Pewter':>18}")
for label in RUNS:
    _, cohorts = store[label]
    fp, ft = pewter_share(cohorts, "Viridian Forest")
    npw, nt = pewter_share(cohorts, "Forest North Gate")
    fr = f"{100*fp/ft:.1f}% ({fp}/{ft})" if ft else "n/a"
    nr = f"{100*npw/nt:.1f}% ({npw}/{nt})" if nt else "n/a"
    print(f"{label:28s} {fr:>16} {nr:>18}")

print("\n=== badge timeline (fraction of updates at each badge count, 2nd half) ===")
for label in RUNS:
    dash, _ = store[label]
    h = dash[len(dash)//2:]
    b = np.array([d["badges"] for d in h])
    print(f"  {label:28s} b0={100*np.mean(b==0):3.0f}%  b1={100*np.mean(b>=1):3.0f}%  (peak {int(b.max())})")
