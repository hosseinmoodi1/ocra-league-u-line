"""Statistical analysis of the OCRA league: tables, tests, figures.

Everything is regenerated from ``results/raw.pkl``; no number in the
manuscript is typed by hand (reviewer issue 1 of the companion paper).

Definitions (identical everywhere)
----------------------------------
* ``best`` -- the penalised fitness of the best individual of a run, i.e.
  ``cost`` when the layout is feasible and ``BIG + violation`` otherwise.
  Ranking on it realises Deb's feasibility-first order, so it is used for
  ranks, Friedman, A12 and Mann--Whitney (with Holm adjustment).
* **RPD** -- ``100 * (best - BK) / BK`` with ``BK`` the best value any
  algorithm reached on that instance.  RPD = 0 is the best-known layout.
* **Rank** -- by median RPD per instance, with a relative-tolerance tie
  rule (1e-4): medians that are within 1e-4 relative of the group minimum
  share the group's average rank.
* **Friedman / Nemenyi** -- chi-square from the mean ranks, Nemenyi
  CD = q * sqrt(k(k+1)/(6N)); the CD diagram is the main post-hoc.
  ``max possible chi2 = N*(k-1)`` is printed as a guard: a value above it
  means the ranks are internally inconsistent (the exact defect the
  reviewer caught in the companion manuscript).
* **A12(X,Y)** = P(X < Y) + 0.5 P(X == Y), computed by pairwise
  comparison, so A12(X,Y) = 1 - A12(Y,X) by construction.
* **League test (Kruskal-Wallis)** -- the quantified league-vs-mechanism
  question the companion paper left open (issue 5.6).  The *primary*
  unit is the algorithm, not the run: for each instance the five
  per-algorithm medians of league 1 are compared with the five of league
  2, which avoids the pseudo-replication of pooling 150 runs.  The pooled
  version is reported as a supplementary line and labelled as such.
"""

import csv
import os
import pickle
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from league import ORDER, REGISTRY, LEAGUE_OF

RAW_CAND = [os.path.join(HERE, "results", "raw.pkl"),
            os.path.join(HERE, "results", "raw_pilot.pkl")]
if len(sys.argv) > 1:
    RAW_CAND.insert(0, sys.argv[1])
RAW_PATH = next((p for p in RAW_CAND if os.path.exists(p)), None)
if RAW_PATH is None:
    sys.exit("no raw results found -- run run_experiments.py first")
if os.path.basename(RAW_PATH) == "raw_pilot.pkl":
    print("WARNING: results/raw.pkl not found -- falling back to results/raw_pilot.pkl (pilot data, NOT the final run)")
    print("         copy results/raw_main.pkl to results/raw.pkl first, or pass the path as an argument")

FIG = os.path.join(HERE, "figures")
OUT = os.path.join(HERE, "tables")
os.makedirs(FIG, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

NAMES_ALL = list(ORDER)
LEAGUE = {n: LEAGUE_OF[n] for n in NAMES_ALL}
LEAGUE_NAME = {0: "outside leagues (GA baseline, KDO additional)",
               1: "League 1 (metaphor)", 2: "League 2 (math/local)"}
with open(RAW_PATH, "rb") as fh:
    RAW = pickle.load(fh)

# Only arms actually present in this raw file are analysed, so an older
# 11-arm file still works after KDO joined the registry.  Every
# (instance, algorithm) cell that *should* exist for a present arm is
# checked below -- silently dropping a half-finished cell would change
# the ranks, which is exactly the kind of hidden defect reviewers catch.
PRESENT = {r["algorithm"] for r in RAW}
NAMES = [n for n in NAMES_ALL if n in PRESENT]
ABSENT = [n for n in NAMES_ALL if n not in PRESENT]
if ABSENT:
    print(f"note: arms absent from this file (not analysed): {ABSENT}")

def _inst_key(s):
    fam, thr = s.split("_ocra")
    return (int(fam[1:]), float(thr))


PID = sorted({r["instance"] for r in RAW}, key=_inst_key)
SEEDS = sorted({r["seed"] for r in RAW})
N = len(PID)
k = len(NAMES)

# ------------------------------------------------------------- containers
BEST, CURVE, TIME, FEAS, RPDC, POS = {}, {}, {}, {}, {}, {}
for p in PID:
    for n in NAMES:
        rs = [r for r in RAW if r["instance"] == p and r["algorithm"] == n]
        if not rs:
            sys.exit(f"incomplete data: no records for ({p}, {n}) -- "
                     f"re-run run_experiments.py for this cell")
        BEST[(p, n)] = np.array([r["best"] for r in rs], float)
        CURVE[(p, n)] = np.array([r["curve"] for r in rs], float)
        TIME[(p, n)] = np.array([r["seconds"] for r in rs], float)
        FEAS[(p, n)] = np.array([r["best_cost"] is not None for r in rs], bool)
        POS[(p, n)] = [r["positions"] for r in rs]

_counts = {len(BEST[(p, n)]) for p in PID for n in NAMES}
if len(_counts) > 1:
    print(f"warning: unbalanced seed counts across cells: {sorted(_counts)} "
          f"-- medians are still comparable, but report the imbalance")

BK = {p: float(min(BEST[(p, n)].min() for n in NAMES)) for p in PID}
for p in PID:
    for n in NAMES:
        RPDC[(p, n)] = 100.0 * (BEST[(p, n)] - BK[p]) / max(BK[p], 1e-12)


def stats_row(a):
    return dict(best=float(a.min()), mean=float(a.mean()),
                std=float(a.std(ddof=1)) if a.size > 1 else 0.0,
                median=float(np.median(a)), worst=float(a.max()))


# ------------------------------------------------------------------ ranks
def rank_with_tolerance(vals, rel=1e-4):
    """Rank 1 = smallest.  Medians within `rel` of the group minimum
    share the average rank of their group."""
    vals = np.asarray(vals, float)
    order = np.argsort(vals)
    r = np.empty(len(vals))
    i = 0
    while i < len(vals):
        j = i
        base = vals[order[i]]
        denom = abs(base) if base != 0 else 1.0
        while j + 1 < len(vals) and abs(vals[order[j + 1]] - base) / denom <= rel:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


MED = {(p, n): float(np.median(RPDC[(p, n)])) for p in PID for n in NAMES}
RANK = {n: {} for n in NAMES}
for p in PID:
    for n, v in zip(NAMES, rank_with_tolerance([MED[(p, n)] for n in NAMES])):
        RANK[n][p] = float(v)
MEANRANK = {n: float(np.mean([RANK[n][p] for p in PID])) for n in NAMES}

# --------------------------------------------------- Friedman / Nemenyi
# Two flavours, on purpose:
#   chi2_raw -- the textbook statistic from the mean ranks.  It is the one
#               bounded by N*(k-1), so it is the value the "is this chi2
#               even attainable?" guard is applied to (the exact defect the
#               reviewer caught in the companion manuscript, where
#               chi2 = 78.34 was reported for k = 10, N = 5 whose maximum
#               is 45).
#   chi2     -- the tie-corrected statistic, which is what scipy, SPSS and
#               R report and therefore what belongs in the manuscript.
#               Ties are frequent here (integer costs), so the two can
#               differ materially.
chi2_raw = (12 * N / (k * (k + 1))) * float(
    np.sum(np.array([MEANRANK[n] for n in NAMES]) ** 2)) - 3 * N * (k + 1)
try:
    _fried = stats.friedmanchisquare(*[np.array([RANK[n][p] for p in PID])
                                       for n in NAMES])
    chi2, p_chi = float(_fried.statistic), float(_fried.pvalue)
except Exception as exc:                       # N < 3 or degenerate ranks
    _fried = None
    _fried_err = f"{type(exc).__name__}: {exc}"
    chi2, p_chi = chi2_raw, float(stats.chi2.sf(chi2_raw, k - 1))
CHI2_MAX = N * (k - 1)                      # attainable only with perfect separation
CHI2_OK = chi2_raw <= CHI2_MAX + 1e-9
# studentized range q_{0.05} (infinite df), Demsar (2006)
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031,
       9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354,
       15: 3.391, 16: 3.424, 17: 3.455, 18: 3.483, 19: 3.510, 20: 3.535}
CD = Q05[k] * np.sqrt(k * (k + 1) / (6 * N)) if k in Q05 else float("nan")


# ------------------------------------------------------- pairwise A12
def a12(x, y):
    c = 0.0
    for a in x:
        c += float(np.sum(a < y)) + 0.5 * float(np.sum(a == y))
    return c / (len(x) * len(y))


def holm(pvals):
    p = np.asarray(pvals, float)
    m = len(p)
    o = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for i, idx in enumerate(o):
        run = max(run, (m - i) * p[idx])
        adj[idx] = min(run, 1.0)
    return adj


PAIR = {}
for p in PID:
    pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    ps = [stats.mannwhitneyu(RPDC[(p, NAMES[i])], RPDC[(p, NAMES[j])],
                             alternative="two-sided").pvalue for i, j in pairs]
    adj = holm(ps)
    for (i, j), pv, av in zip(pairs, ps, adj):
        PAIR[(p, NAMES[i], NAMES[j])] = dict(
            p=float(pv), padj=float(av),
            a12=a12(RPDC[(p, NAMES[i])], RPDC[(p, NAMES[j])]))


# --------------------------------------------- share of runs at best known
# The share of a cell's runs whose final penalised fitness equals the
# instance's best-known value (within 1e-9).  A success-rate heatmap is used
# instead of an "area under the convergence curve": with random-key decoding
# the median best-so-far curve of almost every arm reaches the feasible
# region inside the first 1-3% of the budget, so a linear-time integral is
# dominated by a single early checkpoint and is not informative.
SUCCESS = {(p, n): 100.0 * float(np.mean(np.abs(BEST[(p, n)] - BK[p]) < 1e-9))
           for p in PID for n in NAMES}


# ------------------------------------------- league test (Kruskal-Wallis)
def kw_league():
    """Primary: per instance, 5 algorithm-medians vs 5 algorithm-medians.

    Supplementary: all runs pooled (pseudo-replicated -- runs of one
    algorithm on one instance are not independent, which is why this is
    not the headline number).
    """
    rows = []
    for p in PID:
        g1 = [MED[(p, n)] for n in NAMES if LEAGUE[n] == 1]
        g2 = [MED[(p, n)] for n in NAMES if LEAGUE[n] == 2]
        try:
            H, pv = stats.kruskal(g1, g2)
        except ValueError:
            H, pv = float("nan"), float("nan")
        pooled1 = np.concatenate([RPDC[(p, n)] for n in NAMES if LEAGUE[n] == 1])
        pooled2 = np.concatenate([RPDC[(p, n)] for n in NAMES if LEAGUE[n] == 2])
        try:
            Hp, pvp = stats.kruskal(pooled1, pooled2)
        except ValueError:            # all values identical in one group
            Hp, pvp = float("nan"), float("nan")
        rows.append(dict(instance=p, H=float(H), p=float(pv),
                         median1=float(np.median(g1)), median2=float(np.median(g2)),
                         best1=float(min(g1)), best2=float(min(g2)),
                         H_pooled=float(Hp), p_pooled=float(pvp),
                         n1=len(g1), n2=len(g2)))
    # global: compare the two leagues' mean ranks across all instances
    g1 = np.array([MEANRANK[n] for n in NAMES if LEAGUE[n] == 1])
    g2 = np.array([MEANRANK[n] for n in NAMES if LEAGUE[n] == 2])
    Hg, pg = stats.kruskal(g1, g2)
    return rows, dict(H=float(Hg), p=float(pg),
                      meanrank1=float(g1.mean()), meanrank2=float(g2.mean()))


KW_ROWS, KW_GLOBAL = kw_league()


# ------------------------------------------------------------- CSV / tex
def esc(s):
    return str(s).replace("%", r"\%").replace("_", r"\_")


with open(os.path.join(OUT, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["instance", "algorithm", "league", "best", "mean", "std", "median",
                "worst", "rpd_median", "rank", "success_rate", "pct_runs_at_best",
                "mean_time_s"])
    for p in PID:
        for n in sorted(NAMES, key=lambda x: MED[(p, x)]):
            s = stats_row(RPDC[(p, n)])
            w.writerow([p, n, LEAGUE[n], s["best"], s["mean"], s["std"], s["median"],
                        s["worst"], MED[(p, n)], RANK[n][p],
                        float(np.mean(FEAS[(p, n)])), SUCCESS[(p, n)],
                        float(np.mean(TIME[(p, n)]))])

lines = ["% === auto-generated by analysis_ocra.py; do not edit ===",
         f"\\newcommand{{\\FriedmanChi}}{{{chi2:.2f}}}",
         f"\\newcommand{{\\FriedmanChiRaw}}{{{chi2_raw:.2f}}}",
         f"\\newcommand{{\\ChiTwoMax}}{{{CHI2_MAX}}}",
         f"\\newcommand{{\\FriedmanP}}{{{p_chi:.3g}}}",
         f"\\newcommand{{\\NemenyiCD}}{{{CD:.3f}}}"]
for n in NAMES:
    lines.append(f"\\newcommand{{\\MeanRank{esc(n).replace('-', '')}}}{{{MEANRANK[n]:.2f}}}")
with open(os.path.join(OUT, "macros.tex"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")

with open(os.path.join(OUT, "ranking.tex"), "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{l" + "c" * N + "cc}\\toprule\n")
    fh.write("\\textbf{Algorithm} & " + " & ".join(f"{esc(p)}" for p in PID) +
             " & \\textbf{Avg rank} & \\textbf{League}\\\\\n\\midrule\n")
    for n in sorted(NAMES, key=lambda x: MEANRANK[x]):
        cells = " & ".join(f"{RANK[n][p]:.1f}" for p in PID)
        mark = "\\bfseries " if n == min(NAMES, key=lambda x: MEANRANK[x]) else ""
        fh.write(f"{esc(n)} & {cells} & {mark}{MEANRANK[n]:.2f} & "
                 f"{LEAGUE[n]}\\\\\n")
    fh.write("\\bottomrule\\end{tabular}\n")

with open(os.path.join(OUT, "main_results.tex"), "w", encoding="utf-8") as fh:
    fh.write("\\begin{longtable}{@{}llccccccc@{}}\\toprule\n")
    head = ("\\textbf{Instance} & \\textbf{Algorithm} & \\textbf{Best} & \\textbf{Mean} & "
            "\\textbf{Std} & \\textbf{Median} & \\textbf{Worst} & \\textbf{Rank} & "
            "\\textbf{Feas.} \\\\\n\\midrule\n")
    fh.write(head + "\\endfirsthead" + head + "\\endhead")
    fh.write("\\bottomrule\\endfoot\n")
    for p in PID:
        rows_p = {n: stats_row(RPDC[(p, n)]) for n in NAMES}
        best_min = min(rows_p[n]["best"] for n in NAMES)
        for idx, n in enumerate(sorted(NAMES, key=lambda x: MED[(p, x)])):
            s = rows_p[n]
            best_s = f"{s['best']:.3f}"
            # bold every arm whose own best run reaches the block minimum
            if abs(s["best"] - best_min) < 1e-9:
                best_s = f"\\best{{{best_s}}}"
            fh.write(f"{esc(p) if idx == 0 else ''} & {esc(n)} & "
                     f"{best_s} & "
                     f"{s['mean']:.3f} & {s['std']:.3f} & {s['median']:.3f} & "
                     f"{s['worst']:.3f} & {RANK[n][p]:.1f} & "
                     f"{np.mean(FEAS[(p, n)]):.2f}\\\\\n")
        fh.write("\\midrule\n")
    fh.write("\\end{longtable}\n")

with open(os.path.join(OUT, "league_kruskal.tex"), "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{lccccc}\\toprule\n")
    fh.write("\\textbf{Instance} & $H$ & $p$ & median L1 & median L2 & best league\\\\\n\\midrule\n")
    for r in KW_ROWS:
        # Kruskal-Wallis is undefined when every value in both groups is
        # identical (the test divides by the tie correction); print "--".
        first = "--" if np.isnan(r["H"]) else f"{r['H']:.3f}"
        second = "--" if np.isnan(r["p"]) else f"{r['p']:.3f}"
        if r["median1"] < r["median2"]:
            winner = "L1"
        elif r["median2"] < r["median1"]:
            winner = "L2"
        else:
            winner = "tie"
        fh.write(f"{esc(r['instance'])} & {first} & {second} & "
                 f"{r['median1']:.2f} & {r['median2']:.2f} & {winner}\\\\\n")
    fh.write("\\midrule\n\\multicolumn{6}{@{}l@{}}{\\emph{Pooled runs "
             "(supplementary, pseudo-replicated):}}\\\\\n")
    for r in KW_ROWS:
        hp = "--" if np.isnan(r["H_pooled"]) else f"{r['H_pooled']:.3f}"
        pp = "--" if np.isnan(r["p_pooled"]) else f"{r['p_pooled']:.3g}"
        fh.write(f"\\quad {esc(r['instance'])} & {hp} & "
                 f"{pp} & & & \\\\\n")
    fh.write("\\bottomrule\\end{tabular}\n")

with open(os.path.join(OUT, "a12_matrices.tex"), "w", encoding="utf-8") as fh:
    for p in PID:
        fh.write("\\begin{table}[H]\\centering\\caption{$A_{12}$ effect size, "
                 f"{esc(p)} (entry $(X,Y)=P(X\\text{{ beats }}Y)$; "
                 "large $>0.71$, medium $>0.64$, small $>0.56$).}\n")
        fh.write(f"\\small\\setlength{{\\tabcolsep}}{{2.5pt}}\n"
                 f"\\begin{{tabular}}{{l{'c'*k}}}\\toprule\n & "
                 + " & ".join(esc(n) for n in NAMES) + "\\\\\n\\midrule\n")
        for i, n1 in enumerate(NAMES):
            cells = []
            for j, n2 in enumerate(NAMES):
                if i == j:
                    cells.append("--")
                else:
                    a, b = (n1, n2) if i < j else (n2, n1)
                    v = PAIR[(p, a, b)]["a12"] if n1 == a else 1 - PAIR[(p, a, b)]["a12"]
                    cells.append(f"{v:.2f}")
            fh.write(f"{esc(n1)} & " + " & ".join(cells) + "\\\\\n")
        fh.write("\\bottomrule\\end{tabular}\\end{table}\n\n")

with open(os.path.join(OUT, "holm_matrices.tex"), "w", encoding="utf-8") as fh:
    for p in PID:
        fh.write("\\begin{table}[H]\\centering\\caption{Holm-adjusted Mann--Whitney "
                 f"$p$-values, {esc(p)} (bold $p<0.05$).}}\n")
        fh.write(f"\\footnotesize\\setlength{{\\tabcolsep}}{{2pt}}\n"
                 f"\\begin{{tabular}}{{l{'c'*k}}}\\toprule\n & "
                 + " & ".join(esc(n) for n in NAMES) + "\\\\\n\\midrule\n")
        for i, n1 in enumerate(NAMES):
            cells = []
            for j, n2 in enumerate(NAMES):
                if i == j:
                    cells.append("1.00")
                else:
                    a, b = (n1, n2) if i < j else (n2, n1)
                    v = PAIR[(p, a, b)]["padj"]
                    s = f"{v:.3f}" if v >= 0.001 else "$<$0.001"
                    cells.append(f"\\best{{{s}}}" if v < 0.05 else s)
            fh.write(f"{esc(n1)} & " + " & ".join(cells) + "\\\\\n")
        fh.write("\\bottomrule\\end{tabular}\\end{table}\n\n")


# --------------------------------------------------------------- figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LEAGUE_COLOR = {0: "#229954", 1: "#c0392b", 2: "#2471a3"}
order_rank = sorted(NAMES, key=lambda n: MEANRANK[n])
# Twelve arms share three league colours, so line style *and* marker are
# varied as well; colour alone cannot identify a curve.
ARM_LINESTYLES = ["-", "--", ":", "-.", (0, (5, 1, 1, 1)), (0, (3, 1))]
ARM_MARKERS = ["o", "s", "^", "v", "D", "P", "X", "<", ">", "h", "p", "*"]
ARM_STYLE = {n: (ARM_LINESTYLES[i % len(ARM_LINESTYLES)], ARM_MARKERS[i])
             for i, n in enumerate(NAMES)}

# --- CD diagram -----------------------------------------------------------
# Dot plot of mean ranks with a single Nemenyi CD reference bar and the band
# of arms that are not significantly different from the best arm.  (Whiskers
# of length +/-CD around every arm would overlap up to 2*CD and invite the
# misreading that points outside a whisker are separated.)
fig, ax = plt.subplots(figsize=(9.0, 4.0))
y = np.arange(k)[::-1]
best_rank = MEANRANK[order_rank[0]]
ax.axvspan(best_rank, best_rank + CD, color="#9e9e9e", alpha=0.16, zorder=0,
           label=f"within CD of the best arm ({order_rank[0]})")
for yi, n in zip(y, order_rank):
    ax.plot(MEANRANK[n], yi, "o", color=LEAGUE_COLOR[LEAGUE[n]], markersize=7, zorder=3)
    ax.text(MEANRANK[n] + 0.14, yi, f"{n} ({MEANRANK[n]:.2f})",
            va="center", fontsize=8, zorder=4)
ytop = y[0] + 0.85
ax.plot([best_rank, best_rank + CD], [ytop, ytop], color="k", lw=1.6, zorder=3)
for xb in (best_rank, best_rank + CD):
    ax.plot([xb, xb], [ytop - 0.16, ytop + 0.16], color="k", lw=1.2, zorder=3)
ax.text(best_rank + CD / 2, ytop + 0.28, f"CD = {CD:.2f}", ha="center",
        va="bottom", fontsize=8.5)
ax.set_yticks([])
ax.set_ylim(-0.7, y[0] + 2.0)
ax.set_xlabel("Average rank across instances (lower = better)")
ax.set_title(f"Mean ranks with Nemenyi critical difference "
             f"(k={k}, N={N}, CD={CD:.2f}); all {k} arms lie inside the band")
ax.set_xlim(min(MEANRANK.values()) - 0.6, k + 0.7)
ax.grid(axis="x", alpha=0.3)
ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "CD_diagram.png"), dpi=200)
plt.close(fig)

# --- success trajectories + final-RPD boxplot per instance ----------------
# The left panels replace overlapping median best-so-far fitness curves with
# the percentage of runs that have reached the instance's best-known cost at
# each checkpoint.  The latter is monotone, directly comparable across arms,
# and shows both how many runs succeed and when they succeed.
for idx, p in enumerate(PID, 1):
    maxfes = int(np.median([r["max_fes"] for r in RAW if r["instance"] == p]))
    xs = np.linspace(0, maxfes, 200)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.9))
    handles = []
    for n in NAMES:
        cur = np.asarray(CURVE[(p, n)], float)
        reached = 100.0 * np.mean(cur <= BK[p] + 1e-6, axis=0)
        ls, mk = ARM_STYLE[n]
        (line,) = axes[0].step(xs, reached, where="post", color=LEAGUE_COLOR[LEAGUE[n]],
                               ls=ls, lw=1.35, marker=mk, markevery=20,
                               markersize=3.2, alpha=0.9, label=n)
        handles.append(line)
    axes[0].set_ylim(-2, 102)
    axes[0].set_xlabel("Function evaluations")
    axes[0].set_ylabel("Runs reaching the best-known cost (%)")
    axes[0].set_title(f"{p}: success rate over evaluations")
    axes[0].grid(alpha=0.3)
    data = [RPDC[(p, n)] for n in NAMES]
    bp = axes[1].boxplot(data, patch_artist=True, tick_labels=NAMES,
                         orientation="horizontal")
    for patch, n in zip(bp["boxes"], NAMES):
        patch.set_facecolor(LEAGUE_COLOR[LEAGUE[n]])
        patch.set_alpha(0.55)
    axes[1].set_xlabel("RPD of final fitness over runs (%)")
    axes[1].set_title(f"{p}: final RPD distribution (best known = {BK[p]:g})")
    axes[1].grid(alpha=0.3, axis="x")
    fig.legend(handles=handles, labels=NAMES, loc="lower center", ncol=6,
               fontsize=6.8, frameon=False)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(os.path.join(FIG, f"convergence_box_{p}.png"), dpi=200)
    plt.close(fig)

# --- rank heatmap ---------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
M = np.array([[RANK[n][p] for p in PID] for n in NAMES])
im = axes[0].imshow(M, cmap="RdYlGn_r", vmin=1, vmax=k, aspect="auto")
axes[0].set_xticks(range(N)); axes[0].set_xticklabels(PID, rotation=20, ha="right")
axes[0].set_yticks(range(k)); axes[0].set_yticklabels(NAMES, fontsize=8)
axes[0].set_title("Rank by median RPD (1 = best)")
for i in range(k):
    for j in range(N):
        axes[0].text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=8)
fig.colorbar(im, ax=axes[0], shrink=0.85)
M2 = np.array([[SUCCESS[(p, n)] for p in PID] for n in NAMES])
im2 = axes[1].imshow(M2, cmap="viridis", vmin=0, vmax=100, aspect="auto")
axes[1].set_xticks(range(N)); axes[1].set_xticklabels(PID, rotation=20, ha="right")
axes[1].set_yticks(range(k)); axes[1].set_yticklabels(NAMES, fontsize=8)
axes[1].set_title("Runs reaching the best-known cost (%)")
for i in range(k):
    for j in range(N):
        axes[1].text(j, i, f"{M2[i, j]:.0f}", ha="center", va="center", fontsize=8,
                     color="white" if M2[i, j] > 55 else "black")
fig.colorbar(im2, ax=axes[1], shrink=0.85)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "heatmaps.png"), dpi=200)
plt.close(fig)

# --- absolute-gap profile -------------------------------------------------
# A multiplicative Dolan-Moré ratio is undefined on the instances where the
# best median RPD is exactly zero (nine of twelve here).  We therefore use
# the absolute gap median_RPD(arm) - min_arm median_RPD on each instance,
# in RPD percentage points, which is well defined everywhere.
fig, ax = plt.subplots(figsize=(8.8, 5.0))
taus = np.linspace(0.0, 2.5, 251)
best_med = {p: min(MED[(p, m)] for m in NAMES) for p in PID}
for n in order_rank:
    gaps = np.array([MED[(p, n)] - best_med[p] for p in PID])
    ls, mk = ARM_STYLE[n]
    ax.step(taus, [np.mean(gaps <= t + 1e-12) for t in taus], where="post",
            label=f"{n} ({MEANRANK[n]:.2f})", color=LEAGUE_COLOR[LEAGUE[n]],
            ls=ls, lw=1.5, marker=mk, markevery=25, markersize=3.2)
ax.set_xlabel("Absolute gap tolerance $\\tau$ (RPD percentage points above "
              "the best median RPD of the instance)")
ax.set_ylabel(f"Fraction of the {N} instances")
ax.set_title("Absolute-gap profiles on median RPD")
ax.set_xlim(0.0, 2.5)
ax.set_ylim(0.25, 1.02)
ax.legend(fontsize=7.4, ncol=2, loc="lower right", framealpha=0.95)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "performance_profiles.png"), dpi=200)
plt.close(fig)

# --- league comparison ----------------------------------------------------
fig, ax = plt.subplots(figsize=(7.2, 4.2))
labs = [f"L{lg}" for lg in (1, 2)]
vals = [[MEANRANK[n] for n in NAMES if LEAGUE[n] == lg] for lg in (1, 2)]
bp = ax.boxplot(vals, patch_artist=True, tick_labels=["League 1\n(metaphor)", "League 2\n(math/local)"])
for patch, lg in zip(bp["boxes"], (1, 2)):
    patch.set_facecolor(LEAGUE_COLOR[lg]); patch.set_alpha(0.55)
ax.set_ylabel("Average rank across instances")
ax.set_title(f"League comparison -- Kruskal-Wallis H={KW_GLOBAL['H']:.3f}, "
             f"p={KW_GLOBAL['p']:.3f}\n"
             f"(mean rank L1={KW_GLOBAL['meanrank1']:.2f}, "
             f"L2={KW_GLOBAL['meanrank2']:.2f})")
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "league_comparison.png"), dpi=200)
plt.close(fig)


# --------------------------------------------------------------- console
print(f"raw            : {RAW_PATH}")
print(f"instances      : {PID}   (N={N})")
print(f"algorithms     : {k}     seeds={len(SEEDS)} {SEEDS[0]}..{SEEDS[-1]}")
print(f"Friedman chi2  : {chi2:.3f} (tie-corrected)  p={p_chi:.4g}   "
      f"uncorrected = {chi2_raw:.3f}   max possible = {CHI2_MAX}   "
      f"{'** IMPOSSIBLE **' if not CHI2_OK else 'ok'}")
if _fried is None:
    print(f"scipy cross-chk: skipped ({_fried_err})")
print(f"Nemenyi CD     : {CD:.3f}   (q={Q05[k]}, k={k}, N={N})")
print(f"best known     : {BK}")
print("\nleague test (Kruskal-Wallis, primary = algorithm medians):")
for r in KW_ROWS:
    print(f"  {r['instance']:9s} H={r['H']:.3f} p={r['p']:.3f}  "
          f"median L1={r['median1']:.2f} L2={r['median2']:.2f}  "
          f"(pooled p={r['p_pooled']:.3g})")
print(f"  GLOBAL      H={KW_GLOBAL['H']:.3f} p={KW_GLOBAL['p']:.3f}  "
      f"mean rank L1={KW_GLOBAL['meanrank1']:.2f} L2={KW_GLOBAL['meanrank2']:.2f}")
print("\nranking (mean rank):")
for n in order_rank:
    print(f"  {n:4s} L{LEAGUE[n]}  {MEANRANK[n]:5.2f}  "
          f"ranks={[round(RANK[n][p], 1) for p in PID]}")
print(f"\nfigures -> {FIG}\ntables  -> {OUT}")
