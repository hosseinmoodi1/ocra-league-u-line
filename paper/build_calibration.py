"""Build the budget-calibration table and macros from the pilot raw files.

Sources: results/raw_calib.pkl  (9 instances x 12 arms x 3 seeds at 200*D)
         results/raw_calib2.pkl (t111_ocra2.0 x 12 arms x 3 seeds at 50*D)

For every instance the stored 200-point best-so-far curve is cut at each
candidate budget b*D that the run actually reached (b in {25, 50, 100,
200}); budgets above the measured budget are reported as "--" rather than
clamped, because a clamped value would only repeat the final point.

Rank correlation rho compares the per-arm median RPD ranking at 100*D with
the ranking at the largest measured budget of that instance (200*D, or
50*D for t111_ocra2.0, where the curve ends).  Tied medians get average
ranks, so rho is undefined (printed "--") when every arm ties at the
reference budget.

Outputs
-------
paper/generated/calibration.tex         compact table for the main text
paper/generated/calibration_full.tex    full table (all rows) for the supplement
paper/generated/calibration_macros.tex  macros quoted in the prose
"""
import os
import pickle

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
GEN = os.path.join(HERE, "generated")
os.makedirs(GEN, exist_ok=True)

records = []
for f in ("raw_calib.pkl", "raw_calib2.pkl"):
    with open(os.path.join(RES, f), "rb") as fh:
        records.extend(pickle.load(fh))

NAMES = sorted({r["algorithm"] for r in records})
CAND = [25, 50, 100, 200]


def key_inst(s):
    fam, thr = s.split("_ocra")
    return (int(fam[1:]), float(thr))


INSTANCES = sorted({r["instance"] for r in records}, key=key_inst)
IDX = {(r["instance"], r["algorithm"], r["seed"]): r for r in records}
SEEDS = sorted({r["seed"] for r in records})
BK = {i: min(r["best"] for r in records if r["instance"] == i) for i in INSTANCES}
MEAS = {i: next(r["max_fes"] for r in records if r["instance"] == i) for i in INSTANCES}
DIM = {i: next(r["D"] for r in records if r["instance"] == i) for i in INSTANCES}
REF = {i: MEAS[i] // DIM[i] for i in INSTANCES}


def cut_value(r, cand):
    """best-so-far at budget cand*D, read from the stored 200-pt curve."""
    cut = int(round(cand * r["D"]))
    if cut > r["max_fes"]:
        return None
    m = min(len(r["curve"]), max(1, int(round(200 * cut / max(r["max_fes"], 1)))))
    return r["curve"][m - 1]


def rpd(v, i):
    return 100.0 * (v - BK[i]) / max(BK[i], 1e-12)


def arm_medians(i, cand):
    """median RPD of every arm at budget cand*D (None if not measured)."""
    out = {}
    for n in NAMES:
        vals = []
        for s in SEEDS:
            r = IDX.get((i, n, s))
            if r is None:
                continue
            v = cut_value(r, cand)
            if v is not None:
                vals.append(rpd(v, i))
        out[n] = None if not vals else float(np.median(vals))
    return out


res = {}
for i in INSTANCES:
    full_med = arm_medians(i, REF[i])
    for cand in CAND:
        if cand * DIM[i] > MEAS[i]:
            res[(i, cand)] = None
            continue
        vals = []
        for n in NAMES:
            for s in SEEDS:
                r = IDX.get((i, n, s))
                if r is None:
                    continue
                v = cut_value(r, cand)
                if v is not None:
                    vals.append((rpd(v, i), v <= BK[i] + 1e-9))
        m = [x[0] for x in vals]
        succ = 100.0 * float(np.mean([x[1] for x in vals]))
        # rho of arm medians at this budget vs the reference budget
        med_here = arm_medians(i, cand)
        arms = [n for n in NAMES if med_here[n] is not None and full_med[n] is not None]
        x = np.array([med_here[n] for n in arms], float)
        y = np.array([full_med[n] for n in arms], float)
        if np.allclose(x, x[0]) or np.allclose(y, y[0]):
            rho = float("nan")
        else:
            rho = float(stats.spearmanr(x, y).statistic)
        res[(i, cand)] = dict(succ=succ, rpd=float(np.mean(m)), rho=rho,
                              med=med_here)

# ------------------------------------------------------------- macros
n_run = len(records)
mac = {
    "CalibRecords": str(n_run),
    "CalibSeeds": str(len(SEEDS)),
    "CalibInstances": str(len(INSTANCES)),
    "CalibArms": str(len(NAMES)),
}


def rhos(fam):
    out = []
    for i in INSTANCES:
        if not i.startswith(fam):
            continue
        r = res[(i, 100)]
        if r is not None and np.isfinite(r["rho"]):
            out.append((i, r["rho"]))
    return out


r22 = rhos("t22")
r61 = rhos("t61")
r19 = rhos("t19")
mac["CalibRhoTTwoTwoMin"] = f"{min(v for _, v in r22):.2f}"
mac["CalibRhoTTwoTwoMax"] = f"{max(v for _, v in r22):.2f}"
mac["CalibRhoTSixOneMin"] = f"{min(v for _, v in r61):.2f}"
mac["CalibRhoTSixOneMax"] = f"{max(v for _, v in r61):.2f}"
mac["CalibRhoTOneNineThree"] = f"{dict(r19)['t19_ocra3.0']:.2f}"
rho_undef = [i for i in INSTANCES if res[(i, 100)] is not None and not np.isfinite(res[(i, 100)]["rho"])]
mac["CalibRhoUndefined"] = str(len(rho_undef))
mac["CalibRhoDefined"] = str(len([1 for i in INSTANCES
                                  if res[(i, 100)] is not None and np.isfinite(res[(i, 100)]["rho"])]))
with open(os.path.join(GEN, "calibration_macros.tex"), "w", encoding="utf-8") as fh:
    fh.write("% === auto-generated by paper/build_calibration.py; do not edit ===\n")
    for k, v in mac.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")


# ------------------------------------------------------- compact table
def esc(s):
    return s.replace("_", r"\_")


def cell(r):
    return "--" if r is None else f"{r['succ']:.1f}\\,/\\,{r['rpd']:.2f}"


with open(os.path.join(GEN, "calibration.tex"), "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{@{}lrrccccr@{}}\\toprule\n")
    fh.write("Instance & $D$ & $25\\cdot D$ & $50\\cdot D$ & $100\\cdot D$ & "
             "$200\\cdot D$ & $\\rho$\\\\\n\\midrule\n")
    for i in INSTANCES:
        cells = [cell(res[(i, cand)]) for cand in CAND]
        r100 = res[(i, 100)]
        if r100 is None:
            rho_s = "--"
        elif not np.isfinite(r100["rho"]):
            rho_s = "n/a"
        else:
            rho_s = f"{r100['rho']:.2f}"
        fh.write(f"{esc(i)} & {DIM[i]} & " + " & ".join(cells) +
                 f" & {rho_s}\\\\\n")
    fh.write("\\bottomrule\\end{tabular}\n")

# ---------------------------------------------------------- full table
with open(os.path.join(GEN, "calibration_full.tex"), "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{@{}lrrrr@{}}\\toprule\n")
    fh.write("Instance & Budget $\\times D$ & Success (\\%) & Mean RPD (\\%) & "
             "$\\rho$ vs reference\\\\\n\\midrule\n")
    for i in INSTANCES:
        for cand in CAND:
            r = res[(i, cand)]
            if r is None:
                continue
            rho = "--" if not np.isfinite(r["rho"]) else f"{r['rho']:.3f}"
            fh.write(f"{esc(i)} & {cand} & {r['succ']:.1f} & {r['rpd']:.3f} & "
                     f"{rho}\\\\\n")
        fh.write("\\midrule\n")
    fh.write("\\bottomrule\\end{tabular}\n")

# --------------------------------------------------------------- report
for i in INSTANCES:
    row = []
    for cand in CAND:
        r = res[(i, cand)]
        row.append("  --  " if r is None else f"{r['succ']:5.1f}/{r['rpd']:.3f}")
    r100 = res[(i, 100)]
    rho_s = "--" if r100 is None else ("n/a" if not np.isfinite(r100["rho"]) else f"{r100['rho']:.2f}")
    print(f"{i:13s} D={DIM[i]:4d} maxB={REF[i]:3d}  " + " | ".join(row) + f" | rho {rho_s}")
print(mac)
print("wrote calibration.tex, calibration_full.tex, calibration_macros.tex")
