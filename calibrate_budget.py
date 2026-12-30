"""Budget calibration: pick NFE_PER_DIM from measured convergence curves.

Why one run is enough per (instance, algorithm, seed)
-----------------------------------------------------
Every run stores a 200-point best-so-far curve over its whole budget, so a
single run at budget ``B`` contains the answer "what would the result have
been at any budget b < B" (the curve is monotone).  This script cuts every
curve at a grid of candidate budgets and reports, for each candidate:

* how often each arm still reaches the best-known value (success rate),
* the mean RPD of the incumbent,
* the Spearman correlation of the *final ranking* at that budget with the
  ranking at the full budget (does a small budget change the conclusion?),
* wall-clock cost.

The chosen budget is the smallest candidate whose ranking is already stable
(success within a couple of percent of the plateau) -- the usual rule for
"enough budget without wasting evaluations".

Usage::

    py -3 calibrate_budget.py results/raw_calib.pkl results/raw_calib2.pkl
"""
import os
import pickle
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

paths = sys.argv[1:] or [os.path.join(HERE, "results", "raw_calib.pkl")]
records = []
for p in paths:
    if os.path.exists(p):
        with open(p, "rb") as fh:
            records.extend(pickle.load(fh))
if not records:
    sys.exit("no records -- run run_experiments.py with --tag calib first")

NAMES = sorted({r["algorithm"] for r in records})
INSTANCES = sorted({r["instance"] for r in records})
CANDIDATES = [25, 50, 100, 200]          # evaluations per decision variable

# index: (instance, algorithm, seed) -> record
IDX = {(r["instance"], r["algorithm"], r["seed"]): r for r in records}
SEEDS = sorted({r["seed"] for r in records})

# best known over everything observed (the plateau value)
BK = {}
for i in INSTANCES:
    BK[i] = min(r["best"] for r in records if r["instance"] == i)

print(f"records={len(records)}  instances={INSTANCES}")
print(f"algorithms={len(NAMES)}  seeds={SEEDS}")
print(f"best known per instance: "
      f"{ {k: round(v, 1) for k, v in BK.items()} }\n")

header = (f"{'instance':14s} {'budget':>7s} {'succ%':>6s} {'meanRPD':>8s} "
          f"{'rho':>5s} {'top-3 identical':>15s}")
print(header)
print("-" * len(header))

full_rank_cache = {}


def rpd(v, i):
    return 100.0 * (v - BK[i]) / max(BK[i], 1e-12)


def rank_at(i, cand):
    """Median RPD per algorithm at budget cand -> ranks (1 = best)."""
    med = {}
    for n in NAMES:
        vals = []
        for s in SEEDS:
            r = IDX.get((i, n, s))
            if r is None:
                continue
            cut = int(round(cand * r["D"]))
            m = min(len(r["curve"]), max(1, int(round(
                200 * cut / max(r["max_fes"], 1)))))
            vals.append(rpd(r["curve"][m - 1], i))
        if vals:
            med[n] = float(np.median(vals))
    order = sorted(med, key=med.get)
    ranks = {n: k + 1 for k, n in enumerate(order)}
    return ranks, med


for i in INSTANCES:
    full_ranks, _ = rank_at(i, CANDIDATES[-1])
    full_order = sorted(full_ranks, key=full_ranks.get)
    for cand in CANDIDATES:
        succ, rpds, all_ranks = [], [], {}
        for n in NAMES:
            for s in SEEDS:
                r = IDX.get((i, n, s))
                if r is None:
                    continue
                cut = int(round(cand * r["D"]))
                m = min(len(r["curve"]), max(1, int(round(
                    200 * cut / max(r["max_fes"], 1)))))
                v = r["curve"][m - 1]
                rpds.append(rpd(v, i))
                succ.append(v <= BK[i] + 1e-9)
        ranks, _ = rank_at(i, cand)
        all_ranks = [ranks.get(n, np.nan) for n in NAMES]
        full_vec = [full_ranks.get(n, np.nan) for n in NAMES]
        ok = ~(np.isnan(all_ranks) | np.isnan(full_vec))
        rho = (stats.spearmanr(np.array(all_ranks)[ok],
                               np.array(full_vec)[ok]).statistic
               if ok.sum() > 2 else float("nan"))
        order = sorted(ranks, key=ranks.get)
        same3 = order[:3] == full_order[:3]
        print(f"{i:14s} {cand:7d} {100*np.mean(succ):6.1f} "
              f"{np.mean(rpds):8.3f} {rho:5.2f} "
              f"{'yes' if same3 else 'NO: ' + ','.join(order[:3]):>15s}")

# ---------------------------------------------------------- wall clock
print("\nwall clock per run at the measured budget (seconds):")
per = {}
for r in records:
    per.setdefault((r["instance"], r["algorithm"]), []).append(r["seconds"])
for i in INSTANCES:
    allv = [v for (ii, _), v in per.items() if ii == i]
    flat = [x for sub in allv for x in sub]
    D = next(r["D"] for r in records if r["instance"] == i)
    print(f"  {i:14s} D={D:4d}  mean={np.mean(flat):7.1f}s  "
          f"max={np.max(flat):7.1f}s")

print("\nfull experiment estimate (30 seeds x 11 algorithms, 8 workers):")
for i in INSTANCES:
    D = next(r["D"] for r in records if r["instance"] == i)
    flat = [x for (ii, _), v in per.items() if ii == i for x in v]
    scale = 30 / max(len(SEEDS), 1)
    # the budget this instance was actually measured at, from the records
    meas_fes = next(r["max_fes"] for r in records if r["instance"] == i)
    hours = np.mean(flat) * scale * (200 * D / meas_fes) * 11 / 8 / 3600
    print(f"  {i:14s} ~{hours:6.1f} h   (measured at {meas_fes} FES)")
