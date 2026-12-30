"""Independent audit of every number claimed in paper/main.tex and
paper/supplementary.tex against results/raw.pkl (and the calibration files).

Everything is recomputed from scratch: nothing is imported from
analysis_ocra.py, build_numbers.py or build_calibration.py.  The script checks
(i) the raw grid, (ii) all summary statistics, (iii) every generated macro,
(iv) every generated table (including all A12 and Holm matrices) and
(v) the qualitative prose claims made in the manuscript.

Run:  py -3 paper/audit_paper.py
"""
import itertools
import os
import pickle
import re
import sys
import warnings

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

RAW = os.path.join(ROOT, "results", "raw.pkl")
RES = os.path.join(ROOT, "results")
TAB = os.path.join(ROOT, "tables")
GEN = os.path.join(HERE, "generated")

LEAGUE_OF = {n: 1 for n in ("PSO", "GWO", "WOA", "HHO", "ABC")}
LEAGUE_OF.update({n: 2 for n in ("SA", "TS", "VNS", "DE", "MA")})
LEAGUE_OF.update({"GA": 0, "KDO": 0})
ORDER = ["PSO", "GWO", "WOA", "HHO", "ABC", "SA", "TS", "VNS", "DE", "MA", "GA", "KDO"]

with open(RAW, "rb") as fh:
    raw = pickle.load(fh)

fails, warns = [], []


def check(name, cond, detail=""):
    tag = "OK  " if cond else "FAIL"
    print(f"[{tag}] {name}   {detail}")
    if not cond:
        fails.append((name, detail))


def note(msg):
    print(f"       {msg}")


def inst_key(s):
    fam, thr = s.split("_ocra")
    return (int(fam[1:]), float(thr))


def strip_cell(cell):
    cell = cell.strip()
    changed = True
    while changed:
        changed = False
        m = re.fullmatch(r"\\(?:textbf|best|emph)\{(.*)\}", cell, re.S)
        if m:
            cell = m.group(1).strip()
            changed = True
    cell = re.sub(r"^\\bfseries\s*", "", cell).strip()
    return cell


def parse_tabulars(path):
    """Return a list of tables; each table is a list of rows (list of cells)."""
    txt = open(path, encoding="utf-8").read()
    out = []
    for m in re.finditer(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", txt, re.S):
        body = m.group(1)
        body = re.sub(r"\\(?:toprule|midrule|bottomrule|hline)\b", "", body)
        rows = []
        for chunk in body.split("\\\\"):
            chunk = chunk.strip()
            if not chunk:
                continue
            rows.append([strip_cell(c) for c in chunk.split("&")])
        out.append(rows)
    return out


# ============================================================ 1. structure
print("=" * 78)
print("1. STRUCTURE OF raw.pkl")
print("=" * 78)
n = len(raw)
insts = sorted({r["instance"] for r in raw}, key=inst_key)
algos = [a for a in ORDER if a in {r["algorithm"] for r in raw}]
seeds = sorted({r["seed"] for r in raw})
check("record count == 4320", n == 4320, f"{n}")
check("12 instances", len(insts) == 12, str(insts))
check("12 algorithms", len(algos) == 12, str(algos))
check("seeds 1..30", seeds == list(range(1, 31)), f"{seeds[0]}..{seeds[-1]}")
triples = {(r["instance"], r["algorithm"], r["seed"]) for r in raw}
check("4320 unique (instance, algorithm, seed)", len(triples) == n, f"{len(triples)}")
cells = {}
for r in raw:
    cells.setdefault((r["instance"], r["algorithm"]), 0)
    cells[(r["instance"], r["algorithm"])] += 1
check("144 cells x 30 seeds", len(cells) == 144 and set(cells.values()) == {30},
      f"cells={len(cells)} sizes={sorted(set(cells.values()))}")
check("league labels match registry",
      all(r["league"] == LEAGUE_OF[r["algorithm"]] for r in raw))
check("budget = 100*D in every record",
      all(r["max_fes"] == 100 * r["D"] for r in raw))
check("n_evals == max_fes in every record",
      all(r["n_evals"] == r["max_fes"] for r in raw),
      f"{sum(r['n_evals'] == r['max_fes'] for r in raw)}/{n}")
check("curve length 200 in every record",
      all(len(r["curve"]) == 200 for r in raw))
check("curve monotone non-increasing",
      all(np.all(np.diff(r["curve"]) <= 1e-9) for r in raw))
check("curve[-1] == best",
      all(abs(r["curve"][-1] - r["best"]) < 1e-6 for r in raw))
check("all 4320 runs end with a feasible final layout",
      all(r["best_cost"] is not None for r in raw),
      f"{sum(r['best_cost'] is not None for r in raw)}/{n}")
bad_cost = [r for r in raw if r["best_cost"] is not None
            and abs(r["best_cost"] - r["best"]) > 1e-6]
check("best_cost == best for every feasible run", not bad_cost, f"{len(bad_cost)} mismatches")
inf_feas = [r for r in raw if r["best_cost"] is not None and r["best"] >= 1e6]
check("no feasible best_cost carries the BIG penalty", not inf_feas, f"{len(inf_feas)}")
tot_evals = sum(r["max_fes"] for r in raw)
check("total evaluations == 101,952,000", tot_evals == 101_952_000, f"{tot_evals:,}")
D_by_inst = {}
for r in raw:
    D_by_inst.setdefault(r["instance"], set()).add(r["D"])
check("one D per instance", all(len(v) == 1 for v in D_by_inst.values()),
      str({k: list(v)[0] for k, v in sorted(D_by_inst.items(), key=lambda kv: inst_key(kv[0]))}))

# ============================================================ 2. timings
print()
print("=" * 78)
print("2. TIMINGS")
print("=" * 78)
sec = np.array([r["seconds"] for r in raw])
clean_mask = sec < 10000
corrupt = [r for r in raw if r["seconds"] >= 10000]
clean = [r for r in raw if r["seconds"] < 10000]
check("7 timers >= 10000 s (machine sleep)", len(corrupt) == 7, f"{len(corrupt)}")
note("corrupted: " + ", ".join(f"{r['instance']}/{r['algorithm']}/s{r['seed']}={r['seconds']:.0f}s"
                                for r in corrupt))
tot_all_h = sec.sum() / 3600
tot_clean_h = sec[clean_mask].sum() / 3600
corrupt_h = sum(r["seconds"] for r in corrupt) / 3600
corrupt_mean_h = float(np.mean([r["seconds"] for r in corrupt])) / 3600
note(f"CPU hours including corrupted timers : {tot_all_h:.1f}")
note(f"CPU hours excluding corrupted timers : {tot_clean_h:.1f}")
note(f"corrupted timers total / mean (h)    : {corrupt_h:.1f} / {corrupt_mean_h:.1f}")
check("corrupted timers all on t61_ocra3.0/KDO, seeds 20..26",
      {(r["instance"], r["algorithm"]) for r in corrupt} == {("t61_ocra3.0", "KDO")}
      and sorted(r["seed"] for r in corrupt) == list(range(20, 27)))
med_time = {p: float(np.median([r["seconds"] for r in raw
                                if r["instance"] == p and r["seconds"] < 10000]))
            for p in insts}
slowest = max(clean, key=lambda r: r["seconds"])
slow_ratio = slowest["seconds"] / med_time[slowest["instance"]]
note(f"slowest clean run: {slowest['instance']}/{slowest['algorithm']}/s{slowest['seed']} "
     f"= {slowest['seconds']:.0f}s ({slow_ratio:.1f}x instance median)")
for p in insts:
    rs = [r for r in raw if r["instance"] == p and r["seconds"] < 10000]
    s = np.array([r["seconds"] for r in rs])
    med = np.median(s)
    out = [(r["algorithm"], r["seed"], r["seconds"]) for r in rs if r["seconds"] > 3.5 * med]
    if out:
        note(f"slow-but-kept runs on {p} (median {med:.0f}s): {out}")

# ============================================================ 3. stats
print()
print("=" * 78)
print("3. PER-CELL AND RANKING STATISTICS")
print("=" * 78)
N, k = len(insts), len(algos)
BEST = {(p, a): np.array([r["best"] for r in raw if r["instance"] == p and r["algorithm"] == a], float)
        for p in insts for a in algos}
BK = {p: float(min(BEST[(p, a)].min() for a in algos)) for p in insts}
note("best known (BK) per instance: " + ", ".join(f"{p}={BK[p]:g}" for p in insts))
RPD = {(p, a): 100.0 * (BEST[(p, a)] - BK[p]) / BK[p] for p in insts for a in algos}
MED = {(p, a): float(np.median(RPD[(p, a)])) for p in insts for a in algos}
def stats_row(arr):
    return dict(best=float(arr.min()), mean=float(arr.mean()),
                std=float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
                median=float(np.median(arr)), worst=float(arr.max()))


def rank_tol(vals, rel=1e-4):
    vals = np.asarray(vals, float)
    o = np.argsort(vals)
    r = np.empty(len(vals))
    i = 0
    while i < len(vals):
        j = i
        base = vals[o[i]]
        den = abs(base) if base != 0 else 1.0
        while j + 1 < len(vals) and abs(vals[o[j + 1]] - base) / den <= rel:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


RANK = {a: {} for a in algos}
for p in insts:
    for a, v in zip(algos, rank_tol([MED[(p, a)] for a in algos])):
        RANK[a][p] = float(v)
MEANRANK = {a: float(np.mean([RANK[a][p] for p in insts])) for a in algos}
order = sorted(algos, key=lambda a: MEANRANK[a])
note("mean ranks: " + "  ".join(f"{a}={MEANRANK[a]:.2f}" for a in order))
check("HHO has the lowest mean rank", order[0] == "HHO", f"{order[0]}={MEANRANK[order[0]]:.2f}")
check("ranking order in prose matches data",
      order == ["HHO", "SA", "TS", "PSO", "KDO", "DE", "VNS", "WOA", "GA", "MA", "ABC", "GWO"],
      " > ".join(order))

# Friedman
M = np.array([[RANK[a][p] for p in insts] for a in algos])
fried = stats.friedmanchisquare(*M)
chi2, p_chi = float(fried.statistic), float(fried.pvalue)
chi2_raw = (12 * N / (k * (k + 1))) * float(np.sum(np.array([MEANRANK[a] for a in algos]) ** 2)) - 3 * N * (k + 1)
CD = 3.268 * np.sqrt(k * (k + 1) / (6 * N))
check("Friedman chi2 (tie-corrected) == 43.46", abs(chi2 - 43.46) < 0.005, f"{chi2:.3f}")
check("Friedman p == 9.02e-06", abs(p_chi - 9.02e-06) / 9.02e-06 < 0.01, f"{p_chi:.4g}")
check("chi2_raw == 17.67", abs(chi2_raw - 17.67) < 0.005, f"{chi2_raw:.3f}")
check("chi2_raw <= max possible N*(k-1)=132", chi2_raw <= 132, f"{chi2_raw:.3f} <= 132")
check("Nemenyi CD == 4.810", abs(CD - 4.810) < 0.001, f"{CD:.4f}")
spread = max(MEANRANK.values()) - min(MEANRANK.values())
check("no pair of mean ranks differs by more than CD", spread <= CD, f"spread={spread:.2f} < CD={CD:.2f}")


# Pairwise A12, MWU + Holm
def holm(pv):
    p = np.asarray(pv, float)
    m = len(p)
    o = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for i, idx in enumerate(o):
        run = max(run, (m - i) * p[idx])
        adj[idx] = min(run, 1.0)
    return adj


def a12(x, y):
    c = 0.0
    for a in x:
        c += float(np.sum(a < y)) + 0.5 * float(np.sum(a == y))
    return c / (len(x) * len(y))


pairs = list(itertools.combinations(algos, 2))
PAIR = {}
sig_total, pairs_total = 0, 0
inc = {a: 0 for a in algos}
win = {a: 0 for a in algos}
sig_fam = {"t19": 0, "t22": 0, "t61": 0, "t111": 0}
per_inst_sig = {}
for p in insts:
    pv = []
    for a, b in pairs:
        pv.append(stats.mannwhitneyu(RPD[(p, a)], RPD[(p, b)], alternative="two-sided").pvalue)
    adj = holm(pv)
    s = int(np.sum(adj < 0.05))
    per_inst_sig[p] = s
    sig_fam[p.split("_")[0]] += s
    sig_total += s
    pairs_total += len(pairs)
    for (a, b), q, p0 in zip(pairs, adj, pv):
        av = a12(RPD[(p, a)], RPD[(p, b)])
        PAIR[(p, a, b)] = dict(p=float(p0), padj=float(q), a12=float(av))
        if q < 0.05:
            inc[a] += 1
            inc[b] += 1
            if MED[(p, a)] < MED[(p, b)]:
                win[a] += 1
            elif MED[(p, b)] < MED[(p, a)]:
                win[b] += 1
check("792 pairwise comparisons", pairs_total == 792, f"{pairs_total}")
check("202 significant after Holm at 0.05", sig_total == 202, f"{sig_total}")
note("significant pairs per instance: " + ", ".join(f"{p}={per_inst_sig[p]}" for p in insts))
note("significant pairs per family: " + str(sig_fam))
note("pair-incidences per arm: " + ", ".join(f"{a}={inc[a]}" for a in sorted(algos, key=lambda a: -inc[a])))
note("significant wins (lower median) per arm: " + ", ".join(f"{a}={win[a]}" for a in sorted(algos, key=lambda a: -win[a])))
top2 = sorted(algos, key=lambda a: -inc[a])[:2]
check("significant pairs cluster on the two worst-ranked arms (GWO, ABC)",
      set(top2) == {"GWO", "ABC"} and min(inc["GWO"], inc["ABC"]) > sorted(inc.values())[-3],
      f"top by incidences: {top2} (inc {inc[top2[0]]}, {inc[top2[1]]})")

# ============================================================ 4. league
print()
print("=" * 78)
print("4. LEAGUE TESTS (Kruskal-Wallis)")
print("=" * 78)


def safe_kw(a, b):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            h, pv = stats.kruskal(a, b)
        except ValueError:
            return float("nan"), float("nan")
    return float(h), float(pv)


kw_rows = []
for p in insts:
    g1 = [MED[(p, a)] for a in algos if LEAGUE_OF[a] == 1]
    g2 = [MED[(p, a)] for a in algos if LEAGUE_OF[a] == 2]
    H, pv = safe_kw(g1, g2)
    pooled1 = np.concatenate([RPD[(p, a)] for a in algos if LEAGUE_OF[a] == 1])
    pooled2 = np.concatenate([RPD[(p, a)] for a in algos if LEAGUE_OF[a] == 2])
    Hp, pvp = safe_kw(pooled1, pooled2)
    kw_rows.append(dict(instance=p, H=H, p=pv, H_pooled=Hp, p_pooled=pvp,
                        median1=float(np.median(g1)), median2=float(np.median(g2))))
    note(f"{p:12s} primary H={H:.3f} p={pv:.3f} | pooled H={Hp:.3f} p={pvp:.3g}")
defined = [r for r in kw_rows if not np.isnan(r["p"])]
undefined = [r for r in kw_rows if np.isnan(r["p"])]
n_defined, n_undefined = len(defined), len(undefined)
n_sig = sum(r["p"] < 0.05 for r in defined)
min_p = min(r["p"] for r in defined)
g1 = [MEANRANK[a] for a in algos if LEAGUE_OF[a] == 1]
g2 = [MEANRANK[a] for a in algos if LEAGUE_OF[a] == 2]
Hg, pg = safe_kw(g1, g2)
check("primary league test defined on 8 instances, undefined on 4",
      (n_defined, n_undefined) == (8, 4), f"{n_defined} defined, {n_undefined} undefined")
check("undefined instances are t19 x3 and t22_ocra3.0 (all medians tied)",
      [r["instance"] for r in undefined] == ["t19_ocra1.5", "t19_ocra2.0", "t19_ocra3.0", "t22_ocra3.0"],
      str([r["instance"] for r in undefined]))
check("primary league test significant in 0 of 8 defined instances", n_sig == 0, f"{n_sig}")
check("smallest primary p == 0.194", abs(min_p - 0.194) < 0.001, f"{min_p:.4f}")
check("global H == 0.538", abs(Hg - 0.538) < 0.001, f"{Hg:.4f}")
check("global p == 0.463", abs(pg - 0.463) < 0.001, f"{pg:.4f}")
check("mean ranks of leagues 6.83 vs 6.13", abs(np.mean(g1) - 6.83) < 0.01 and abs(np.mean(g2) - 6.13) < 0.01,
      f"{np.mean(g1):.3f} vs {np.mean(g2):.3f}")
check("league means separated by less than one rank position", abs(np.mean(g1) - np.mean(g2)) < 1.0,
      f"{abs(np.mean(g1) - np.mean(g2)):.2f}")
pooled_sig = sum(1 for r in kw_rows if not np.isnan(r["p_pooled"]) and r["p_pooled"] < 0.05)
check("pooled (pseudo-replicated) significant in 11 of 12", pooled_sig == 11, f"{pooled_sig}")

# ============================================================ 5. derived data
print()
print("=" * 78)
print("5. DERIVED QUANTITIES AND PROSE CLAIMS")
print("=" * 78)
zero_med = {a: sum(1 for p in insts if abs(MED[(p, a)]) < 1e-12) for a in algos}
runs_best = {a: sum(1 for r in raw if r["algorithm"] == a
                    and abs(r["best"] - BK[r["instance"]]) < 1e-9) for a in algos}
runs_best_111 = {a: sum(1 for r in raw if r["algorithm"] == a and r["instance"].startswith("t111")
                        and abs(r["best"] - BK[r["instance"]]) < 1e-9) for a in algos}
feas_arm = {a: 100.0 * float(np.mean([r["feasible_rate"] for r in raw if r["algorithm"] == a]))
            for a in algos}
n111 = sum(1 for r in raw if r["instance"].startswith("t111")) // len(algos)
runs_per_arm = n // len(algos)
FAM = {"t19": "TOneNine", "t22": "TTwoTwo", "t61": "TSixOne", "t111": "TOneOneOne"}
fam_rank = {a: {} for a in algos}
fam_runs = {a: {} for a in algos}
for a in algos:
    for fam in FAM:
        ps = [p for p in insts if p.startswith(fam)]
        fam_rank[a][fam] = float(np.mean([RANK[a][p] for p in ps]))
        fam_runs[a][fam] = sum(1 for r in raw if r["algorithm"] == a
                               and r["instance"] in ps
                               and abs(r["best"] - BK[r["instance"]]) < 1e-9)
min_rpd = {p: min(MED[(p, a)] for a in algos) for p in insts}
max_rpd = {p: max(MED[(p, a)] for a in algos) for p in insts}
profile_best = {a: sum(1 for p in insts if abs(MED[(p, a)] - min_rpd[p]) < 1e-9) for a in algos}
feas_rates = [r["feasible_rate"] for r in raw]
fr_min_rec = min(raw, key=lambda r: r["feasible_rate"])
tied_19 = min(sum(1 for a in algos if abs(RANK[a][p] - 6.5) < 1e-9)
              for p in insts if p.startswith("t19"))
tied_22_3 = sum(1 for a in algos if abs(RANK[a]["t22_ocra3.0"] - 6.5) < 1e-9)
tied_22_2 = sum(1 for a in algos if abs(RANK[a]["t22_ocra2.0"] - 5.0) < 1e-9)

# peak OCRA ratio of layouts at the best-known cost
from ocra.problem import OCRAProblem          # noqa: E402
from run_experiments import load_instance     # noqa: E402


def peak_ocra_ratio(positions, d):
    P = np.asarray(positions, int)
    n_, m_ = d["t"].shape
    exist = d["exist"]
    z = int(P.max())
    ATA = np.zeros((z, 2))
    RTA = np.zeros((z, 2))
    for j in range(m_):
        for i in np.flatnonzero(exist[:, j]):
            k = int(P[i, j]) - 1
            ATA[k, :] += d["q"][j] * d["a"][i, j, :]
            RTA[k, :] += d["q"][j] * d["Fr"][k] * d["b"][i, j, :]
    mask = RTA > 0
    return float(np.max(ATA[mask] / RTA[mask])) if mask.any() else 0.0


peak = {}
for fam in ("t61", "t111"):
    for thr in ("1.5", "2.0", "3.0"):
        p = f"{fam}_ocra{thr}"
        d = OCRAProblem(load_instance(p)).d
        vals = [peak_ocra_ratio(r["positions"], d) for r in raw
                if r["instance"] == p and abs(r["best"] - BK[p]) < 1e-9
                and r["positions"] is not None]
        peak[(fam, thr)] = max(vals)
note("peak OCRA ratio at best-known layouts: "
     + ", ".join(f"{k[0]}_{k[1]}={v:.2f}" for k, v in peak.items()))

hho_it = {}
for fam in ("t19", "t22", "t61", "t111"):
    p0 = next(p for p in insts if p.startswith(fam))
    rec = next(r for r in raw if r["instance"] == p0)
    hho_it[fam] = max(1, (int(rec["max_fes"]) - 50) // 50)
note("HHO iteration limits T: " + ", ".join(f"{k}={v}" for k, v in hho_it.items()))

# instances table evidence
for p in insts:
    rs = [r for r in raw if r["instance"] == p]
    at_bk = sum(1 for r in rs if abs(r["best"] - BK[p]) < 1e-9)
    note(f"{p:12s} BK={BK[p]:g} runs_at_best={at_bk}/{len(rs)}  median_time={med_time[p]:.0f}s")
    check(f"{p}: all 360 final runs feasible", len(rs) == 360 and all(r["best_cost"] is not None for r in rs))

# -- 19-task: most runs of most arms reach best known
for p in sorted([x for x in insts if x.startswith("t19")]):
    at_bk = [sum(1 for r in raw if r["instance"] == p and r["algorithm"] == a
                 and abs(r["best"] - BK[p]) < 1e-9) for a in algos]
    arms_gt50 = sum(c > 15 for c in at_bk)
    note(f"{p}: runs at best per arm = {dict(zip(algos, at_bk))}")
    check(f"{p}: 'most runs of most arms reach BK' (>=7 of 12 arms with >50% runs at BK)",
          arms_gt50 >= 7, f"{arms_gt50}/12 arms with >50% runs at BK; total {sum(at_bk)}/360")

# -- 111-task: HHO only zero median RPD; reaches BK in most runs
for p in sorted([x for x in insts if x.startswith("t111")]):
    zero = [a for a in algos if MED[(p, a)] == 0.0]
    at_bk = {a: sum(1 for r in raw if r["instance"] == p and r["algorithm"] == a
                    and abs(r["best"] - BK[p]) < 1e-9) for a in algos}
    top = max(at_bk, key=at_bk.get)
    note(f"{p}: zero median RPD arms = {zero}; runs at best top5 = "
         + ", ".join(f"{a}:{at_bk[a]}" for a in sorted(at_bk, key=lambda a: -at_bk[a])[:5]))
    check(f"{p}: HHO is the only arm with zero median RPD", zero == ["HHO"], str(zero))
    check(f"{p}: HHO reaches BK in the most individual runs", top == "HHO",
          f"top={top} ({at_bk[top]} runs), HHO={at_bk['HHO']}")

# -- HHO advantage on 111 vs small
for p in insts:
    note(f"{p:12s} HHO median RPD {MED[(p, 'HHO')]:7.3f} rank {RANK['HHO'][p]:4.1f} | "
         f"KDO {MED[(p, 'KDO')]:8.3f} | GA {MED[(p, 'GA')]:8.3f}")

# -- 22-task: only a small minority of runs reach BK
for p in ("t22_ocra2.0", "t22_ocra3.0"):
    at_bk = sum(1 for r in raw if r["instance"] == p and abs(r["best"] - BK[p]) < 1e-9)
    note(f"{p}: {at_bk}/360 runs at BK ({100 * at_bk / 360:.1f}%)")
    check(f"{p}: small minority of runs reach BK (<25%)", at_bk / 360 < 0.25, f"{at_bk}/360")
for p in ("t22_ocra2.0", "t22_ocra3.0"):
    r = sorted(RANK[a][p] for a in algos)
    ties = sum(1 for i in range(len(r)) for j in range(i + 1, len(r)) if abs(r[i] - r[j]) < 1e-9)
    note(f"{p}: ranks = {[round(RANK[a][p], 1) for a in order]}; tied pairs = {ties}")

# -- 61/111: runs at BK lowest at tightest threshold
for fam in ("t61", "t111"):
    vals = {}
    for thr in ("1.5", "2.0", "3.0"):
        p = f"{fam}_ocra{thr}"
        vals[thr] = sum(1 for r in raw if r["instance"] == p and abs(r["best"] - BK[p]) < 1e-9)
    check(f"{fam}: runs at best lowest at threshold 1.5", vals["1.5"] < vals["2.0"] and vals["1.5"] < vals["3.0"],
          str(vals))

# -- KDO and GA positions
check("KDO mean rank 5.50, behind HHO, SA, TS, PSO", abs(MEANRANK["KDO"] - 5.50) < 0.005 and
      all(MEANRANK[a] < MEANRANK["KDO"] for a in ("HHO", "SA", "TS", "PSO")),
      f"KDO={MEANRANK['KDO']:.2f}")
check("GA mean rank 7.71", abs(MEANRANK["GA"] - 7.71) < 0.005, f"{MEANRANK['GA']:.2f}")
for p in sorted([x for x in insts if x.startswith("t111")]):
    note(f"{p}: KDO median RPD={MED[(p, 'KDO')]:.2f} (rank {RANK['KDO'][p]:.1f}) "
         f"vs HHO {MED[(p, 'HHO')]:.2f} (rank {RANK['HHO'][p]:.1f})")

# feasibility rates
fr = sorted(((r["feasible_rate"], r["instance"], r["algorithm"], r["seed"]) for r in raw))
note(f"lowest feasible_rate: {100 * fr[0][0]:.1f}% ({fr[0][1]}/{fr[0][2]}/s{fr[0][3]}); "
     f"highest {100 * fr[-1][0]:.1f}%; mean {100 * np.mean(feas_rates):.1f}%; "
     f"median {100 * np.median(feas_rates):.1f}%")
check("feasibility macros source values (min 5.9 at t22_ocra1.5/ABC/s27; mean 91.6; median 99.9)",
      abs(100 * fr[0][0] - 5.9) < 0.05 and (fr[0][1], fr[0][2], fr[0][3]) == ("t22_ocra1.5", "ABC", 27)
      and abs(100 * np.mean(feas_rates) - 91.6) < 0.05
      and abs(100 * np.median(feas_rates) - 99.9) < 0.05)

# ============================================================ 6. calibration
print()
print("=" * 78)
print("6. BUDGET CALIBRATION (raw_calib*.pkl)")
print("=" * 78)
cal = []
for f in ("raw_calib.pkl", "raw_calib2.pkl"):
    with open(os.path.join(RES, f), "rb") as fh:
        cal.extend(pickle.load(fh))
CINST = sorted({r["instance"] for r in cal}, key=inst_key)
CNAMES = sorted({r["algorithm"] for r in cal})
CSEEDS = sorted({r["seed"] for r in cal})
CIDX = {(r["instance"], r["algorithm"], r["seed"]): r for r in cal}
CBK = {i: min(r["best"] for r in cal if r["instance"] == i) for i in CINST}
CMEAS = {i: next(r["max_fes"] for r in cal if r["instance"] == i) for i in CINST}
CDIM = {i: next(r["D"] for r in cal if r["instance"] == i) for i in CINST}
CREF = {i: CMEAS[i] // CDIM[i] for i in CINST}
CCAND = [25, 50, 100, 200]
check("calibration: 360 records, 3 seeds, 10 instances, 12 arms",
      (len(cal), len(CSEEDS), len(CINST), len(CNAMES)) == (360, 3, 10, 12),
      f"{len(cal)}, {len(CSEEDS)}, {len(CINST)}, {len(CNAMES)}")


def ccut(r, cand):
    cut = int(round(cand * r["D"]))
    if cut > r["max_fes"]:
        return None
    m = min(len(r["curve"]), max(1, int(round(200 * cut / max(r["max_fes"], 1)))))
    return r["curve"][m - 1]


def crpd(v, i):
    return 100.0 * (v - CBK[i]) / max(CBK[i], 1e-12)


def carm_med(i, cand):
    out = {}
    for nme in CNAMES:
        vals = []
        for s in CSEEDS:
            r = CIDX.get((i, nme, s))
            if r is None:
                continue
            v = ccut(r, cand)
            if v is not None:
                vals.append(crpd(v, i))
        out[nme] = None if not vals else float(np.median(vals))
    return out


cres = {}
for i in CINST:
    full_med = carm_med(i, CREF[i])
    for cand in CCAND:
        if cand * CDIM[i] > CMEAS[i]:
            cres[(i, cand)] = None
            continue
        vals = []
        for nme in CNAMES:
            for s in CSEEDS:
                r = CIDX.get((i, nme, s))
                if r is None:
                    continue
                v = ccut(r, cand)
                if v is not None:
                    vals.append((crpd(v, i), v <= CBK[i] + 1e-9))
        m = [x[0] for x in vals]
        succ = 100.0 * float(np.mean([x[1] for x in vals]))
        mh = carm_med(i, cand)
        arms = [nme for nme in CNAMES if mh[nme] is not None and full_med[nme] is not None]
        x = np.array([mh[nme] for nme in arms], float)
        y = np.array([full_med[nme] for nme in arms], float)
        if np.allclose(x, x[0]) or np.allclose(y, y[0]):
            rho = float("nan")
        else:
            rho = float(stats.spearmanr(x, y).statistic)
        cres[(i, cand)] = dict(succ=succ, rpd=float(np.mean(m)), rho=rho)


def crhos(fam):
    return [(i, cres[(i, 100)]["rho"]) for i in CINST
            if i.startswith(fam) and cres[(i, 100)] is not None and np.isfinite(cres[(i, 100)]["rho"])]


rho_undef = [i for i in CINST if cres[(i, 100)] is not None and not np.isfinite(cres[(i, 100)]["rho"])]
calib_expected = {
    "CalibRecords": str(len(cal)), "CalibSeeds": str(len(CSEEDS)),
    "CalibInstances": str(len(CINST)), "CalibArms": str(len(CNAMES)),
    "CalibRhoTTwoTwoMin": f"{min(v for _, v in crhos('t22')):.2f}",
    "CalibRhoTTwoTwoMax": f"{max(v for _, v in crhos('t22')):.2f}",
    "CalibRhoTSixOneMin": f"{min(v for _, v in crhos('t61')):.2f}",
    "CalibRhoTSixOneMax": f"{max(v for _, v in crhos('t61')):.2f}",
    "CalibRhoTOneNineThree": f"{dict(crhos('t19'))['t19_ocra3.0']:.2f}",
    "CalibRhoUndefined": str(len(rho_undef)),
    "CalibRhoDefined": str(len([1 for i in CINST if cres[(i, 100)] is not None
                                and np.isfinite(cres[(i, 100)]["rho"])])),
}

# ============================================================ 7. macros
print()
print("=" * 78)
print("7. GENERATED MACROS vs RECOMPUTED")
print("=" * 78)


def parse_macros(path):
    d = {}
    txt = open(path, encoding="utf-8").read()
    for m in re.finditer(r"\\newcommand\{\\([A-Za-z0-9]+)\}\{(.*?)\}\s*$", txt, re.M):
        d[m.group(1)] = m.group(2).strip()
    return d


nums = parse_macros(os.path.join(GEN, "numbers.tex"))
mcs = parse_macros(os.path.join(TAB, "macros.tex"))
cals = parse_macros(os.path.join(GEN, "calibration_macros.tex"))


def fmt_int(v):
    return f"{v:,}".replace(",", "{,}")


def esc(s):
    return str(s).replace("_", r"\_")


corrupt_insts = sorted({r["instance"] for r in corrupt})
corrupt_seeds = sorted(r["seed"] for r in corrupt)
t111_times = [med_time[p] for p in insts if p.startswith("t111")]
t61_times = [med_time[p] for p in insts if p.startswith("t61")]
t22_times = [med_time[p] for p in insts if p.startswith("t22")]
t19_times = [med_time[p] for p in insts if p.startswith("t19")]

# --- ranking sensitivity and 111-task evidence (independent recomputation) ---
arm_mean_rpd = {a: float(np.mean([np.mean(RPD[(p, a)]) for p in insts])) for a in algos}
order_mrpd = sorted(algos, key=lambda a: arm_mean_rpd[a])
pos_mrpd = {a: i + 1 for i, a in enumerate(order_mrpd)}
insts_ex111 = [p for p in insts if not p.startswith("t111")]
mr_ex111 = {a: float(np.mean([RANK[a][p] for p in insts_ex111])) for a in algos}
order_ex111 = sorted(algos, key=lambda a: mr_ex111[a])
pos_ex111 = {a: i + 1 for i, a in enumerate(order_ex111)}
sens = {}
for thr in ("1.5", "2.0", "3.0"):
    ps_ = [f"t{fam}_ocra{thr}" for fam in ("19", "22", "61", "111")]
    cols = [[RANK[a][p] for p in ps_] for a in algos]
    chi_, p_ = stats.friedmanchisquare(*cols)
    sens[thr] = (float(chi_), float(p_))
sens_holm = holm([sens[t][1] for t in ("1.5", "2.0", "3.0")])
t111_ps = [p for p in insts if p.startswith("t111")]
succ111_audit = {a: [100.0 * sum(1 for r in raw if r["instance"] == p and r["algorithm"] == a
                                 and abs(r["best"] - BK[p]) < 1e-9) / 30.0
                     for p in t111_ps] for a in algos}
t19_ps = [p for p in insts if p.startswith("t19")]
t19_succ_audit = {a: [100.0 * sum(1 for r in raw if r["instance"] == p and r["algorithm"] == a
                                  and abs(r["best"] - BK[p]) < 1e-9) / 30.0
                      for p in t19_ps] for a in algos}
t19_perfect_audit = {thr: sum(1 for a in algos
                               if abs(t19_succ_audit[a][("1.5", "2.0", "3.0").index(thr)] - 100.0) < 1e-9)
                      for thr in ("1.5", "2.0", "3.0")}
opp111_audit = {}
for opp in ("SA", "WOA", "PSO", "TS"):
    cnt = 0
    for p in t111_ps:
        key = (p, "HHO", opp) if (p, "HHO", opp) in PAIR else (p, opp, "HHO")
        if PAIR[key]["padj"] < 0.05:
            cnt += 1
    opp111_audit[opp] = cnt
next_cost_audit = min(r["best"] for r in raw if r["instance"].startswith("t111")
                      and r["best"] > BK["t111_ocra2.0"] + 1e-9)
from collections import Counter as _Counter
off_counts_audit = _Counter(round(r["best"], 6) for r in raw
                            if r["instance"] == "t111_ocra2.0" and r["best"] > BK["t111_ocra2.0"] + 1e-9)
off_cost_audit = off_counts_audit.most_common(1)[0][0]
off_runs_audit = off_counts_audit.most_common(1)[0][1]
best_med_audit = {p: min(MED[(p, a)] for a in algos) for p in insts}
gap_audit = {}
for a in ("HHO", "SA", "PSO", "KDO"):
    g = np.array([MED[(p, a)] - best_med_audit[p] for p in insts])
    gap_audit[a] = {t: float(np.mean(g <= t + 1e-12)) for t in (0.5, 2.0)}
note("mean RPD (%) ranking: " + ", ".join(f"{a}={arm_mean_rpd[a]:.3f}" for a in order_mrpd))
note("mean rank excl. t111: " + ", ".join(f"{a}={mr_ex111[a]:.2f}" for a in order_ex111))
note("Friedman sensitivity (one threshold per family): "
     + ", ".join(f"{thr}: chi2={sens[thr][0]:.2f} p={sens[thr][1]:.3g}" for thr in sens))
note("t111 runs at best per arm: " + ", ".join(f"{a}={succ111_audit[a]}" for a in ("HHO", "SA", "TS", "PSO", "WOA")))
note("HHO Holm-significant t111 instances vs SA/WOA/PSO/TS: " + str(opp111_audit))
note("t111_ocra2.0 modal non-BK cost: " + f"{off_cost_audit:g} ({off_runs_audit} runs)")

expected = {
    "NRuns": fmt_int(n), "NInstances": str(len(insts)),
    "RunsPerInstance": str(n // len(insts)), "NAlgos": str(len(algos)),
    "NSeeds": str(len(seeds)), "CurvePoints": str(len(raw[0]["curve"])),
    "RecoveryFactor": "0.90", "SeedFirst": str(seeds[0]), "SeedLast": str(seeds[-1]),
    "BudgetPerDim": str(int(round(raw[0]["max_fes"] / raw[0]["D"]))),
    "PopSize": "50", "TotalEvals": fmt_int(tot_evals),
    "TotalCpuHours": f"{tot_clean_h:.1f}", "TotalCpuHoursAll": f"{tot_all_h:.1f}",
    "DroppedTimers": str(len(corrupt)),
    "CorruptTimerMeanHours": f"{corrupt_mean_h:.1f}",
    "CorruptTimerTotalHours": f"{corrupt_h:.1f}",
    "CorruptSeedFirst": str(corrupt_seeds[0]), "CorruptSeedLast": str(corrupt_seeds[-1]),
    "CorruptInstance": esc(corrupt_insts[0]), "CorruptAlgo": corrupt[0]["algorithm"],
    "TimeTOneNineMin": f"{min(t19_times):.0f}", "TimeTOneNineMax": f"{max(t19_times):.0f}",
    "TimeTTwoTwoMin": f"{min(t22_times):.0f}", "TimeTTwoTwoMax": f"{max(t22_times):.0f}",
    "TimeTSixOneMin": f"{min(t61_times):.0f}", "TimeTSixOneMax": f"{max(t61_times):.0f}",
    "TimeTOneOneOneMin": f"{min(t111_times):.0f}", "TimeTOneOneOneMax": f"{max(t111_times):.0f}",
    "TimeTOneOneOneMinMinutes": f"{min(t111_times) / 60:.0f}",
    "TimeTOneOneOneMaxMinutes": f"{max(t111_times) / 60:.0f}",
    "SlowestRunSeconds": f"{slowest['seconds']:.0f}",
    "SlowestRunRatio": f"{slow_ratio:.1f}",
    "SlowestRunSeed": str(slowest["seed"]), "SlowestRunAlgo": slowest["algorithm"],
    "RunsAllFeasible": str(sum(1 for r in raw if r["best_cost"] is not None)),
    "FeasRateMinPct": f"{100 * min(feas_rates):.1f}",
    "FeasRateMaxPct": f"{100 * max(feas_rates):.1f}",
    "FeasMeanPct": f"{100 * np.mean(feas_rates):.1f}",
    "FeasMedianPct": f"{100 * np.median(feas_rates):.1f}",
    "FeasMinInstance": esc(fr_min_rec["instance"]),
    "FeasMinAlgo": fr_min_rec["algorithm"], "FeasMinSeed": str(fr_min_rec["seed"]),
    "LeagueH": f"{Hg:.3f}", "LeagueP": f"{pg:.3f}",
    "LeagueMeanRankLOne": f"{np.mean(g1):.2f}", "LeagueMeanRankLTwo": f"{np.mean(g2):.2f}",
    "LeagueMinP": f"{min_p:.3f}", "LeagueNSig": str(n_sig),
    "LeagueNDefined": str(n_defined), "LeagueNUndefined": str(n_undefined),
    "HolmSigPairs": str(sig_total), "HolmPairsMax": str(pairs_total),
    "HolmSigTOneNine": str(sig_fam["t19"]), "HolmSigTTwoTwo": str(sig_fam["t22"]),
    "HolmSigTSixOne": str(sig_fam["t61"]), "HolmSigTOneOneOne": str(sig_fam["t111"]),
    "LeaguePooledSig": str(pooled_sig),
    "BestAlgoName": order[0], "BestAlgoRank": f"{MEANRANK[order[0]]:.2f}",
    "WorstAlgoName": order[-1], "WorstAlgoRank": f"{MEANRANK[order[-1]]:.2f}",
    "KDOrank": f"{MEANRANK['KDO']:.2f}", "GArank": f"{MEANRANK['GA']:.2f}",
    "FamilyTOneOneOneBestArm": max(runs_best_111, key=runs_best_111.get),
    "FamilyTOneOneOneBestRuns": str(max(runs_best_111.values())),
    "FamilyTOneOneOneNextArm": sorted(runs_best_111.items(), key=lambda kv: -kv[1])[1][0],
    "FamilyTOneOneOneNextRuns": str(sorted(runs_best_111.values())[-2]),
    "HolmWinTopArm": max(win, key=win.get), "HolmWinTop": str(max(win.values())),
    "HolmSigPct": f"{100.0 * sig_total / pairs_total:.1f}",
    "RankSpread": f"{spread:.2f}",
    "TiedArmsTOneNine": str(tied_19), "TiedArmsTTwoTwo": str(tied_22_2),
    "TiedArmsTTwoThree": str(tied_22_3),
    "PeakRatioTSixOneOneFive": f"{peak[('t61', '1.5')]:.4f}",
    "PeakRatioTSixOneTwo": f"{peak[('t61', '2.0')]:.2f}",
    "PeakRatioTSixOneThree": f"{peak[('t61', '3.0')]:.2f}",
    "PeakRatioTOneOneOneOneFive": f"{peak[('t111', '1.5')]:.4f}",
    "PeakRatioTOneOneOneTwo": f"{peak[('t111', '2.0')]:.2f}",
    "PeakRatioTOneOneOneThree": f"{peak[('t111', '3.0')]:.2f}",
    "HHOTIterTOneNine": str(hho_it["t19"]),
    "HHOTIterTTwoTwo": str(hho_it["t22"]),
    "HHOTIterTSixOne": str(hho_it["t61"]),
    "HHOTIterTOneOneOne": str(hho_it["t111"]),
    "ProfileBestMax": str(max(profile_best.values())),
    # --- ranking sensitivity and 111-task evidence ---
    "FamRankOtherTOneOneOne": f"{fam_rank['PSO']['t111']:.2f}",
    "MeanRPTopArm": order_mrpd[0],
    "MeanRPTop": f"{arm_mean_rpd[order_mrpd[0]]:.2f}",
    "MeanRPHHO": f"{arm_mean_rpd['HHO']:.2f}",
    "MeanRPHHOPos": str(pos_mrpd['HHO']),
    "MeanRankExTOneOneOneHHO": f"{mr_ex111['HHO']:.2f}",
    "MeanRankExTOneOneOneTop": f"{min(mr_ex111.values()):.2f}",
    "MeanRankExTOneOneOneTopArm": order_ex111[0],
    "MeanRankExTOneOneOneTopArmTwo": order_ex111[1],
    "MeanRankExTOneOneOneHHOPos": str(pos_ex111['HHO']),
    "FriedmanSensChiOneFive": f"{sens['1.5'][0]:.2f}",
    "FriedmanSensPOneFive": f"{sens['1.5'][1]:.3f}",
    "FriedmanSensChiTwo": f"{sens['2.0'][0]:.2f}",
    "FriedmanSensPTwo": f"{sens['2.0'][1]:.3f}",
    "FriedmanSensChiThree": f"{sens['3.0'][0]:.2f}",
    "FriedmanSensPThree": f"{sens['3.0'][1]:.3f}",
    "FriedmanSensPHolmMin": f"{min(sens_holm):.3f}",
    "TOneOneOneHHOSuccMin": f"{min(succ111_audit['HHO']):.0f}",
    "TOneOneOneHHOSuccMax": f"{max(succ111_audit['HHO']):.0f}",
    "TOneOneOneSASuccMin": f"{min(succ111_audit['SA']):.0f}",
    "TOneOneOneSASuccMax": f"{max(succ111_audit['SA']):.0f}",
    "TOneOneOneHHOMeanRPDMin": f"{min(np.mean(RPD[(p, 'HHO')]) for p in t111_ps):.2f}",
    "TOneOneOneHHOMeanRPDMax": f"{max(np.mean(RPD[(p, 'HHO')]) for p in t111_ps):.2f}",
    "TOneOneOneSAMeanRPDMin": f"{min(np.mean(RPD[(p, 'SA')]) for p in t111_ps):.2f}",
    "TOneOneOneSAMeanRPDMax": f"{max(np.mean(RPD[(p, 'SA')]) for p in t111_ps):.2f}",
    "TOneOneOneNextCost": f"{next_cost_audit:g}",
    "TOneOneOneStepCost": f"{next_cost_audit - BK['t111_ocra2.0']:g}",
    "HHOsigTOneOneOnevsSA": str(opp111_audit["SA"]),
    "HHOsigTOneOneOnevsWOA": str(opp111_audit["WOA"]),
    "HHOsigTOneOneOnevsPSO": str(opp111_audit["PSO"]),
    "HHOsigTOneOneOnevsTS": str(opp111_audit["TS"]),
    "TOneNinePerfectOneFive": str(t19_perfect_audit["1.5"]),
    "TOneNinePerfectTwo": str(t19_perfect_audit["2.0"]),
    "TOneNinePerfectThree": str(t19_perfect_audit["3.0"]),
    "TOneNineSuccMin": f"{min(min(v) for v in t19_succ_audit.values()):.1f}",
    "TOneNineSuccMax": f"{max(max(v) for v in t19_succ_audit.values()):.1f}",
    "GapProfHHOHalf": f"{gap_audit['HHO'][0.5]:.2f}",
    "GapProfHHOTwo": f"{gap_audit['HHO'][2.0]:.2f}",
    "TOneOneOneOffCost": f"{off_cost_audit:g}",
    "TOneOneOneOffRuns": str(off_runs_audit),
    "TOneOneOneOffRPD": f"{100.0 * (off_cost_audit - BK['t111_ocra2.0']) / BK['t111_ocra2.0']:.3f}",
    "TOneOneOneSuccTwoHHO": f"{succ111_audit['HHO'][1]:.0f}",
    "TOneOneOneSuccTwoSA": f"{succ111_audit['SA'][1]:.0f}",
    "TOneOneOneSuccTwoPSO": f"{succ111_audit['PSO'][1]:.0f}",
    "TOneOneOneSuccTwoWOA": f"{succ111_audit['WOA'][1]:.0f}",
    "GapProfSAHalf": f"{gap_audit['SA'][0.5]:.2f}",
    "GapProfSATwo": f"{gap_audit['SA'][2.0]:.2f}",
    "GapProfPSOHalf": f"{gap_audit['PSO'][0.5]:.2f}",
    "GapProfPSOTwo": f"{gap_audit['PSO'][2.0]:.2f}",
    "GapProfKDOHalf": f"{gap_audit['KDO'][0.5]:.2f}",
    "GapProfKDOTwo": f"{gap_audit['KDO'][2.0]:.2f}",
}
for a in algos:
    expected[f"HolmInc{a}"] = str(inc[a])
for a in algos:
    expected[f"RunsAtBest{a}"] = str(runs_best[a])
for p in insts:
    fam, thr = p.split("_ocra")
    expected[f"BKCost{FAM[fam]}{ {'1.5': 'OneFive', '2.0': 'Two', '3.0': 'Three'}[thr] }"] = f"{BK[p]:g}"
for a in algos:
    expected[f"ZeroMedian{a}"] = str(zero_med[a])
    expected[f"FeasMean{a}"] = f"{feas_arm[a]:.1f}"
    expected[f"HolmWin{a}"] = str(win[a])
    expected[f"HolmLoss{a}"] = str(inc[a] - win[a])
    expected[f"ProfileBest{a}"] = str(profile_best[a])
    for fam, fk in FAM.items():
        expected[f"FamRank{a}{fk}"] = f"{fam_rank[a][fam]:.2f}"
        expected[f"RunsAtBest{a}{fk}"] = str(fam_runs[a][fam])

mismatch = []
for key in sorted(set(nums) | set(expected)):
    got = nums.get(key, "<missing>")
    want = expected.get(key, "<unexpected>")
    if got != want:
        mismatch.append(f"{key}: file={got} recomputed={want}")
check("all numbers.tex macros match independent recomputation", not mismatch,
      f"{len(mismatch)} mismatches" if mismatch else f"{len(expected)} macros")
for m in mismatch:
    note("  " + m)

for key, want in calib_expected.items():
    got = cals.get(key, "<missing>")
    check(f"calibration_macros.tex \\{key} == {want}", got == want, f"file={got} recomputed={want}")
check("calibration macros set matches recomputation",
      set(cals) == set(calib_expected), f"extra={sorted(set(cals) - set(calib_expected))} "
      f"missing={sorted(set(calib_expected) - set(cals))}")

for key, want in {"FriedmanChi": f"{chi2:.2f}", "FriedmanChiRaw": f"{chi2_raw:.2f}",
                  "ChiTwoMax": "132", "FriedmanP": f"{p_chi:.3g}", "NemenyiCD": f"{CD:.3f}"}.items():
    got = mcs.get(key, "<missing>")
    check(f"macros.tex \\{key} == {want}", got == want, f"file={got} recomputed={want}")
for a in algos:
    got = mcs.get(f"MeanRank{a}", "<missing>")
    check(f"macros.tex \\MeanRank{a} == {MEANRANK[a]:.2f}", got == f"{MEANRANK[a]:.2f}", f"file={got}")

# every macro referenced in main.tex / supplementary.tex is generated
std = {"RPD", "CD", "NFE", "OCRA", "SC", "TC", "Fr", "BIG", "HHO", "ABC", "PSO", "GWO", "WOA",
       "SA", "TS", "VNS", "DE", "MA", "GA", "KDO", "IEEE", "II", "III", "IV", "V", "VI"}
for fname in ("main.tex", "supplementary.tex"):
    fpath = os.path.join(HERE, fname)
    if not os.path.exists(fpath):
        note(f"{fname} not present yet -- macro-use check skipped")
        continue
    tex = open(fpath, encoding="utf-8").read()
    used = set(re.findall(r"\\([A-Z][A-Za-z0-9]*)", tex))
    undef = sorted(u for u in used if u not in std and u not in nums and u not in mcs and u not in cals)
    check(f"all macros referenced in {fname} are generated", not undef, str(undef))

# ============================================================ 8. tables
print()
print("=" * 78)
print("8. GENERATED TABLES vs RECOMPUTED")
print("=" * 78)


def rows_equal(name, got_rows, exp_rows):
    if len(got_rows) != len(exp_rows):
        check(f"{name}: row count", False, f"file={len(got_rows)} recomputed={len(exp_rows)}")
        return
    bad = []
    for ri, (gr, er) in enumerate(zip(got_rows, exp_rows)):
        if len(gr) != len(er):
            bad.append(f"row {ri}: cols {len(gr)} vs {len(er)}")
            continue
        for ci, (g, e) in enumerate(zip(gr, er)):
            if g != e:
                bad.append(f"row {ri} col {ci}: file={g!r} recomputed={e!r}")
    check(f"{name}: every cell matches", not bad, "; ".join(bad[:6]) if bad else f"{len(exp_rows)} rows")
    for b in bad[:12]:
        note("  " + b)


# --- instances.tex
tab = parse_tabulars(os.path.join(GEN, "instances.tex"))[0]
exp = []
for p in insts:
    data = load_instance(p)
    prob = OCRAProblem(data)
    rs = [r for r in raw if r["instance"] == p]
    at = sum(1 for r in rs if abs(r["best"] - BK[p]) < 1e-9)
    exp.append([esc(p), str(prob.n), str(prob.m), str(prob.D), f"{rs[0]['max_fes']:,}",
                f"{BK[p]:g}", f"{at}/{len(rs)}", f"{med_time[p]:.0f}"])
rows_equal("instances.tex", tab[1:], exp)

# --- families.tex
tab = parse_tabulars(os.path.join(GEN, "families.tex"))[0]
exp = []
for fam in ("t19", "t22", "t61", "t111"):
    data = load_instance(f"{fam}_ocra1.5")
    prob = OCRAProblem(data)
    dd = prob.d
    c_ = np.asarray(dd["c"], float)
    q_ = np.asarray(dd["q"], float)
    TC_ = np.asarray(dd["TC"], float)
    c_s = f"{c_[0]:g} (all)" if np.allclose(c_, c_[0]) else "/".join(f"{v:g}" for v in c_)
    q_s = f"{q_[0]:.2f} (all)" if np.allclose(q_, q_[0]) else "/".join(f"{v:.2f}" for v in q_)
    arcs_ = int(dd["precList"].shape[0]) if hasattr(dd["precList"], "shape") else len(dd["precList"])
    ts_ = dd.get("timeScale", 1)
    ts_ = 1 if ts_ is None else ts_
    exp.append([fam, str(prob.n), str(prob.m), f"{dd['SC']:g}", c_s, q_s,
                f"{TC_.min():g}--{TC_.max():g}", str(arcs_), str(ts_)])
rows_equal("families.tex", tab[1:], exp)

# --- arm_summary.tex
tab = parse_tabulars(os.path.join(GEN, "arm_summary.tex"))[0]
exp = [[a, str(LEAGUE_OF[a]), f"{MEANRANK[a]:.2f}", str(zero_med[a]),
        f"{runs_best[a]}/{runs_per_arm}", f"{runs_best_111[a]}/{n111}",
        f"{feas_arm[a]:.1f}"] for a in order]
rows_equal("arm_summary.tex", tab[1:], exp)

# --- alt_summary.tex (ranking sensitivity)
tab = parse_tabulars(os.path.join(GEN, "alt_summary.tex"))[0]
exp = []
for a in order:
    best_ex111 = min(mr_ex111.values())
    exp.append([a, f"{MEANRANK[a]:.2f}", f"{mr_ex111[a]:.2f}", f"{arm_mean_rpd[a]:.3f}",
                str(pos_mrpd[a])])
rows_equal("alt_summary.tex", tab[1:], exp)

# --- family_ranks.tex
tab = parse_tabulars(os.path.join(GEN, "family_ranks.tex"))[0]
exp = [[a, f"{fam_rank[a]['t19']:.2f}", f"{fam_rank[a]['t22']:.2f}",
        f"{fam_rank[a]['t61']:.2f}", f"{fam_rank[a]['t111']:.2f}",
        f"{MEANRANK[a]:.2f}"] for a in order]
rows_equal("family_ranks.tex", tab[1:], exp)

# --- median_rpd.tex
tab = parse_tabulars(os.path.join(GEN, "median_rpd.tex"))[0]
exp = [[a] + [f"{MED[(p, a)]:.3f}" for p in insts] for a in order]
hdr = [c.replace(r"\_", "_") for c in tab[0][1:]]
check("median_rpd.tex: instance header", hdr == insts, str(hdr))
rows_equal("median_rpd.tex", tab[1:], exp)

# --- ranking.tex
tab = parse_tabulars(os.path.join(TAB, "ranking.tex"))[0]
exp = [[a] + [f"{RANK[a][p]:.1f}" for p in insts] + [f"{MEANRANK[a]:.2f}", str(LEAGUE_OF[a])]
       for a in order]
rows_equal("ranking.tex", tab[1:], exp)

# --- timing_arm.tex
tab = parse_tabulars(os.path.join(GEN, "timing_arm.tex"))[0]
exp = []
for a in algos:
    ts = np.array([r["seconds"] for r in clean if r["algorithm"] == a], float)
    exp.append([a, str(len(ts)), f"{ts.sum() / 3600:.1f}", f"{ts.mean():.1f}",
                f"{np.median(ts):.1f}", f"{ts.max():.1f}"])
rows_equal("timing_arm.tex", tab[1:], exp)

# --- league_kruskal.tex
tab = parse_tabulars(os.path.join(TAB, "league_kruskal.tex"))[0]
exp = []
for r in kw_rows:
    h = "--" if np.isnan(r["H"]) else f"{r['H']:.3f}"
    pv = "--" if np.isnan(r["p"]) else f"{r['p']:.3f}"
    m1, m2 = r["median1"], r["median2"]
    winner = "L1" if m1 < m2 else ("L2" if m2 < m1 else "tie")
    exp.append([esc(r["instance"]), h, pv, f"{m1:.2f}", f"{m2:.2f}", winner])
rows_equal("league_kruskal.tex (primary rows)", tab[1:1 + len(exp)], exp)
pooled_rows = tab[1 + len(exp) + 1:]
exp_pool = []
for r in kw_rows:
    hp = "--" if np.isnan(r["H_pooled"]) else f"{r['H_pooled']:.3f}"
    pp = "--" if np.isnan(r["p_pooled"]) else f"{r['p_pooled']:.3g}"
    exp_pool.append([f"\\quad {esc(r['instance'])}", hp, pp, "", "", ""])
rows_equal("league_kruskal.tex (pooled rows)", pooled_rows, exp_pool)

# --- a12 and holm matrices
for which, fname in (("a12", "a12_matrices.tex"), ("holm", "holm_matrices.tex")):
    tabs = parse_tabulars(os.path.join(TAB, fname))
    check(f"{fname}: 12 tables", len(tabs) == len(insts), f"{len(tabs)}")
    bad = []
    for p, tb in zip(insts, tabs):
        header = [strip_cell(c) for c in tb[0]]
        if header[1:] != algos:
            bad.append(f"{p}: header {header[1:]}")
        body = tb[1:]
        if len(body) != k:
            bad.append(f"{p}: {len(body)} body rows")
            continue
        for i, n1 in enumerate(algos):
            if body[i][0] != n1:
                bad.append(f"{p}: row label {body[i][0]} != {n1}")
            for j, n2 in enumerate(algos):
                g = body[i][1 + j]
                if i == j:
                    want = "--" if which == "a12" else "1.00"
                    if g != want:
                        bad.append(f"{p}/{n1}/{n2}: file={g} want={want}")
                    continue
                a_, b_ = (n1, n2) if i < j else (n2, n1)
                rec = PAIR[(p, a_, b_)]
                if which == "a12":
                    v = rec["a12"] if n1 == a_ else 1.0 - rec["a12"]
                    want = f"{v:.2f}"
                    if g != want:
                        bad.append(f"{p}/{n1}/{n2}: file={g} want={want}")
                else:
                    v = rec["padj"]
                    s = f"{v:.3f}" if v >= 0.001 else "$<$0.001"
                    want = f"\\best{{{s}}}" if v < 0.05 else s
                    # note: parse_tabulars strips \best{}; compare stripped
                    want_s = strip_cell(want)
                    if g != want_s:
                        bad.append(f"{p}/{n1}/{n2}: file={g} want={want_s}")
    check(f"{fname}: all {len(tabs)} x {k*k} cells match", not bad,
          "; ".join(bad[:6]) if bad else "full matrices")
    for b in bad[:10]:
        note("  " + b)

# --- main_results.tex (longtable with RPD statistics)
txt = open(os.path.join(TAB, "main_results.tex"), encoding="utf-8").read()
body = txt.split("\\endfoot", 1)[1].split("\\end{longtable}", 1)[0]
body = re.sub(r"\\(?:toprule|midrule|bottomrule|endfirsthead|endhead|endfoot)\b", "", body)
bad = []
nrows_checked = 0
cur_p = None
for chunk in body.split("\\\\"):
    chunk = chunk.strip()
    if not chunk:
        continue
    raw_cells = [c.strip() for c in chunk.split("&")]
    cells = [strip_cell(c) for c in raw_cells]
    if len(cells) != 9:
        bad.append(f"row cols {len(cells)}: {cells[:2]}")
        continue
    if cells[0]:
        cur_p = cells[0].replace(r"\_", "_")
    p, a = cur_p, cells[1]
    if p not in insts or a not in algos:
        bad.append(f"bad key {p}/{a}")
        continue
    s = stats_row(RPD[(p, a)])
    best_min = min(stats_row(RPD[(p, aa)])["best"] for aa in algos)
    want_best = f"{s['best']:.3f}"
    should_best = abs(s["best"] - best_min) < 1e-9
    if raw_cells[2].startswith("\\best{") != should_best:
        bad.append(f"{p}/{a}: bold-best flag {raw_cells[2]!r} should_best={should_best}")
    succ = np.mean([r["best_cost"] is not None for r in raw
                    if r["instance"] == p and r["algorithm"] == a])
    want = [cells[0], a, want_best, f"{s['mean']:.3f}", f"{s['std']:.3f}",
            f"{s['median']:.3f}", f"{s['worst']:.3f}", f"{RANK[a][p]:.1f}", f"{succ:.2f}"]
    for ci, (g, e) in enumerate(zip(cells, want)):
        if g != e:
            bad.append(f"{p}/{a} col {ci}: file={g!r} want={e!r}")
    nrows_checked += 1
check("main_results.tex: all 144 rows match", nrows_checked == 144 and not bad,
      f"{nrows_checked} rows; " + ("; ".join(bad[:6]) if bad else "ok"))
for b in bad[:12]:
    note("  " + b)

# --- calibration tables
ctab = parse_tabulars(os.path.join(GEN, "calibration.tex"))[0]
exp = []
for i in CINST:
    def ccell(cand):
        r = cres[(i, cand)]
        return "--" if r is None else f"{r['succ']:.1f}\\,/\\,{r['rpd']:.2f}"
    r100 = cres[(i, 100)]
    if r100 is None:
        rho_s = "--"
    elif not np.isfinite(r100["rho"]):
        rho_s = "n/a"
    else:
        rho_s = f"{r100['rho']:.2f}"
    exp.append([esc(i), str(CDIM[i])] + [ccell(c) for c in CCAND] + [rho_s])
rows_equal("calibration.tex", ctab[1:], exp)

ftab = parse_tabulars(os.path.join(GEN, "calibration_full.tex"))[0]
exp = []
for i in CINST:
    for cand in CCAND:
        r = cres[(i, cand)]
        if r is None:
            continue
        rho_s = "--" if not np.isfinite(r["rho"]) else f"{r['rho']:.3f}"
        exp.append([esc(i), str(cand), f"{r['succ']:.1f}", f"{r['rpd']:.3f}", rho_s])
rows_equal("calibration_full.tex", ftab[1:], exp)

print()
print("=" * 78)
print("SUMMARY")
print("=" * 78)
if fails:
    print(f"{len(fails)} FAILED checks:")
    for name, detail in fails:
        print(f"  - {name}: {detail}")
else:
    print("ALL CHECKS PASSED")
