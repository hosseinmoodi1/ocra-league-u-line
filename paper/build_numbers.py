"""Build the auto-generated numbers and tables used by the manuscript.

Reads results/raw.pkl (the single source of every benchmark number in the
paper) and tables/summary.csv (derived from the same file by
analysis_ocra.py) and writes

  paper/generated/numbers.tex        macros quoted in the main text
  paper/generated/instances.tex      Table 2 (instances and budget)
  paper/generated/arm_summary.tex    Table 5 (arm-level summary)
  paper/generated/family_ranks.tex   mean rank per task family
  paper/generated/median_rpd.tex     median-RPD matrix (arm x instance)
  paper/generated/timing_arm.tex     per-arm wall-clock summary
  paper/generated/supp_figures.tex   Figure blocks of the supplement

No number in the manuscript prose is typed by hand.
"""
import csv
import itertools
import os
import pickle
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from ocra.problem import OCRAProblem          # noqa: E402
from run_experiments import load_instance     # noqa: E402
from league import LEAGUE_OF, ORDER            # noqa: E402

RAW = os.path.join(ROOT, "results", "raw.pkl")
SUM = os.path.join(ROOT, "tables", "summary.csv")
GEN = os.path.join(HERE, "generated")
os.makedirs(GEN, exist_ok=True)


def inst_key(s):
    fam, thr = s.split("_ocra")
    return (int(fam[1:]), float(thr))


def esc(s):
    return str(s).replace("_", r"\_")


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


def peak_ocra_ratio(positions, d):
    """Peak station OCRA ratio ATA/RTA of one layout (positions is n x m, 1-based)."""
    P = np.asarray(positions, int)
    n, m = d["t"].shape
    exist = d["exist"]
    z = int(P.max())
    ATA = np.zeros((z, 2))
    RTA = np.zeros((z, 2))
    for j in range(m):
        for i in np.flatnonzero(exist[:, j]):
            k = int(P[i, j]) - 1
            ATA[k, :] += d["q"][j] * d["a"][i, j, :]
            RTA[k, :] += d["q"][j] * d["Fr"][k] * d["b"][i, j, :]
    mask = RTA > 0
    return float(np.max(ATA[mask] / RTA[mask])) if mask.any() else 0.0


def main():
    with open(RAW, "rb") as fh:
        raw = pickle.load(fh)
    with open(SUM, newline="", encoding="utf-8") as fh:
        summary = list(csv.DictReader(fh))

    insts = sorted({r["instance"] for r in raw}, key=inst_key)
    algos = [n for n in ORDER if n in {r["algorithm"] for r in raw}]
    seeds = sorted({r["seed"] for r in raw})
    nruns = len(raw)

    BK = {p: min(r["best"] for r in raw if r["instance"] == p) for p in insts}
    med = {}
    mean_rpd = {}
    for p in insts:
        for n in algos:
            a = np.array([r["best"] for r in raw
                          if r["instance"] == p and r["algorithm"] == n], float)
            rpd = 100.0 * (a - BK[p]) / max(BK[p], 1e-12)
            med[(p, n)] = float(np.median(rpd))
            mean_rpd[(p, n)] = float(np.mean(rpd))
    arm_mean_rpd = {a: float(np.mean([mean_rpd[(p, a)] for p in insts]))
                    for a in algos}
    order_mrpd = sorted(algos, key=lambda a: arm_mean_rpd[a])
    pos_mrpd = {a: i + 1 for i, a in enumerate(order_mrpd)}

    # --- pairwise Holm on RPD (same procedure as analysis_ocra.py) --------
    sig_pairs = 0
    max_pairs = 0
    inc = {a: 0 for a in algos}          # significant pairs each arm appears in
    win_count = {a: 0 for a in algos}    # significant pairs where the arm has lower median
    sig_fam = {"t19": 0, "t22": 0, "t61": 0, "t111": 0}
    sig_pairs_by_inst = {}
    for p in insts:
        pairs = list(itertools.combinations(algos, 2))
        max_pairs += len(pairs)
        pv = []
        for a, b in pairs:
            xa = np.array([r["best"] for r in raw
                           if r["instance"] == p and r["algorithm"] == a], float)
            xb = np.array([r["best"] for r in raw
                           if r["instance"] == p and r["algorithm"] == b], float)
            ra = 100.0 * (xa - BK[p]) / BK[p]
            rb = 100.0 * (xb - BK[p]) / BK[p]
            pv.append(stats.mannwhitneyu(ra, rb, alternative="two-sided").pvalue)
        adj = holm(pv)
        s_here = int(np.sum(adj < 0.05))
        sig_pairs += s_here
        sig_fam[p.split("_")[0]] += s_here
        sig_pairs_by_inst[p] = {(a, b) for (a, b), q in zip(pairs, adj) if q < 0.05}
        for (a, b), q in zip(pairs, adj):
            if q < 0.05:
                inc[a] += 1
                inc[b] += 1
                if med[(p, a)] < med[(p, b)]:
                    win_count[a] += 1
                elif med[(p, b)] < med[(p, a)]:
                    win_count[b] += 1

    # --- league test (primary, algorithm medians) -------------------------
    kws = []
    for p in insts:
        g1 = [med[(p, n)] for n in algos if LEAGUE_OF[n] == 1]
        g2 = [med[(p, n)] for n in algos if LEAGUE_OF[n] == 2]
        try:
            H, pv = stats.kruskal(g1, g2)
        except ValueError:
            H, pv = float("nan"), float("nan")
        kws.append((H, pv))
    good_p = [pv for H, pv in kws if not np.isnan(pv)]
    n_defined = len(good_p)
    n_undefined = len(kws) - n_defined
    n_sig = sum(1 for pv in good_p if pv < 0.05)
    min_p = min(good_p)

    # pooled-runs league test (supplementary, pseudo-replicated)
    pooled_sig = 0
    for p in insts:
        g1 = [100.0 * (r["best"] - BK[p]) / BK[p] for r in raw
              if r["instance"] == p and LEAGUE_OF[r["algorithm"]] == 1]
        g2 = [100.0 * (r["best"] - BK[p]) / BK[p] for r in raw
              if r["instance"] == p and LEAGUE_OF[r["algorithm"]] == 2]
        try:
            _, pp = stats.kruskal(g1, g2)
            pooled_sig += int(pp < 0.05)
        except ValueError:
            pass

    feas_rates = [r["feasible_rate"] for r in raw]

    # global test on mean ranks (read mean ranks from summary.csv)
    meanrank = {}
    rank_of = {}
    for n in algos:
        rows = [r for r in summary if r["algorithm"] == n]
        meanrank[n] = float(np.mean([float(r["rank"]) for r in rows]))
        rank_of[n] = {r["instance"]: float(r["rank"]) for r in rows}
    g1 = [meanrank[n] for n in algos if LEAGUE_OF[n] == 1]
    g2 = [meanrank[n] for n in algos if LEAGUE_OF[n] == 2]
    Hg, pg = stats.kruskal(g1, g2)
    order_mr = sorted(algos, key=lambda a: meanrank[a])
    # mean rank without the 111-task family (the family that drives HHO's lead)
    insts_ex111 = [p for p in insts if not p.startswith("t111")]
    meanrank_ex111 = {a: float(np.mean([rank_of[a][p] for p in insts_ex111]))
                      for a in algos}
    order_ex111 = sorted(algos, key=lambda a: meanrank_ex111[a])
    pos_ex111 = {a: i + 1 for i, a in enumerate(order_ex111)}
    # Friedman sensitivity: one threshold per family (independent families)
    sens = {}
    for thr in ("1.5", "2.0", "3.0"):
        ps = [f"t{fam}_ocra{thr}" for fam in ("19", "22", "61", "111")]
        cols = [[rank_of[a][p] for p in ps] for a in algos]
        chi, pv = stats.friedmanchisquare(*cols)
        sens[thr] = (float(chi), float(pv))
    sens_holm = holm([sens[t][1] for t in ("1.5", "2.0", "3.0")])
    # success rates (share of runs at best) on the 111-task and 19-task families
    n_seeds_inst = len(seeds)
    succ111 = {a: [100.0 * sum(1 for r in raw if r["instance"] == p
                               and r["algorithm"] == a
                               and abs(r["best"] - BK[p]) < 1e-9) / n_seeds_inst
                   for p in insts if p.startswith("t111")] for a in algos}
    t19_succ = {a: [100.0 * sum(1 for r in raw if r["instance"] == p
                                and r["algorithm"] == a
                                and abs(r["best"] - BK[p]) < 1e-9) / n_seeds_inst
                    for p in insts if p.startswith("t19")] for a in algos}
    t19_perfect = {thr: sum(1 for a in algos
                            if abs(t19_succ[a][("1.5", "2.0", "3.0").index(thr)] - 100.0) < 1e-9)
                   for thr in ("1.5", "2.0", "3.0")}
    # absolute-gap profile of HHO at a few tolerances (RPD percentage points)
    best_med = {p: min(med[(p, a)] for a in algos) for p in insts}
    hho_gap = np.array([med[(p, "HHO")] - best_med[p] for p in insts])
    gap_prof = {t: float(np.mean(hho_gap <= t + 1e-12)) for t in (0.0, 0.5, 1.0, 2.0)}
    # HHO vs named arms on the 111-task family: number of instances with
    # a Holm-significant difference (out of 3)
    opp111 = {}
    for opp in ("SA", "WOA", "PSO", "TS"):
        opp111[opp] = sum(1 for p in insts if p.startswith("t111")
                          and (("HHO", opp) in sig_pairs_by_inst[p]
                               or (opp, "HHO") in sig_pairs_by_inst[p]))
    # best non-BK value observed on the 111-task family (next cost level)
    next_cost_111 = min(r["best"] for r in raw if r["instance"].startswith("t111")
                        and r["best"] > BK["t111_ocra2.0"] + 1e-9)
    # modal non-BK cost on t111_ocra2.0 (the second point of the two-point mixture)
    from collections import Counter
    off_counts = Counter(round(r["best"], 6) for r in raw
                         if r["instance"] == "t111_ocra2.0"
                         and r["best"] > BK["t111_ocra2.0"] + 1e-9)
    off_cost_111 = off_counts.most_common(1)[0][0]
    off_runs_111 = off_counts.most_common(1)[0][1]
    # absolute-gap profile values for the leading arms at tau = 0.5 and 2.0
    gap_prof_all = {}
    for a in ("HHO", "SA", "TS", "PSO", "KDO"):
        g = np.array([med[(p, a)] - best_med[p] for p in insts])
        gap_prof_all[a] = {t: float(np.mean(g <= t + 1e-12)) for t in (0.0, 0.5, 2.0)}

    # --- timings (drop runs whose timer was corrupted by a machine sleep) -
    clean = [r for r in raw if r["seconds"] < 10000]
    corrupt = [r for r in raw if r["seconds"] >= 10000]
    dropped = len(corrupt)
    cpu_hours = sum(r["seconds"] for r in clean) / 3600.0
    cpu_hours_all = sum(r["seconds"] for r in raw) / 3600.0
    corrupt_h = sum(r["seconds"] for r in corrupt) / 3600.0
    corrupt_mean_h = float(np.mean([r["seconds"] for r in corrupt])) / 3600.0
    corrupt_insts = sorted({r["instance"] for r in corrupt})
    corrupt_algos = sorted({r["algorithm"] for r in corrupt})
    corrupt_seeds = sorted({r["seed"] for r in corrupt})
    slowest = max(clean, key=lambda r: r["seconds"])
    med_time = {}
    for p in insts:
        med_time[p] = float(np.median([r["seconds"] for r in raw
                                       if r["instance"] == p and r["seconds"] < 10000]))
    slow_ratio = slowest["seconds"] / med_time[slowest["instance"]]

    # --- per-instance table -------------------------------------------------
    rows_tex = []
    fr_vals = []
    for p in insts:
        data = load_instance(p)
        prob = OCRAProblem(data)
        fr_vals.extend(float(v) for v in np.ravel(prob.d["Fr"]))
        rs = [r for r in raw if r["instance"] == p]
        bk = BK[p]
        at_bk = sum(1 for r in rs if abs(r["best"] - bk) < 1e-9)
        rows_tex.append(
            f"{p.replace('_', chr(92) + '_')} & {prob.n} & {prob.m} & {prob.D} & "
            f"{rs[0]['max_fes']:,} & {bk:g} & {at_bk}/{len(rs)} & {med_time[p]:.0f} \\\\"
        )
    with open(os.path.join(GEN, "instances.tex"), "w", encoding="utf-8") as fh:
        fh.write("\\begin{tabular}{lrrrrrrr}\\toprule\n")
        fh.write("Instance & $n$ & $m$ & $D$ & NFE & Best known & Runs at best & "
                 "Median time (s) \\\\\n\\midrule\n")
        fh.write("\n".join(rows_tex))
        fh.write("\n\\bottomrule\\end{tabular}\n")

    # --- benchmark family structure (input data, independent of threshold) --
    fam_rows = []
    for fam in ("t19", "t22", "t61", "t111"):
        data = load_instance(f"{fam}_ocra1.5")
        prob = OCRAProblem(data)
        dd = prob.d
        c = np.asarray(dd["c"], float)
        q = np.asarray(dd["q"], float)
        TC = np.asarray(dd["TC"], float)
        c_s = f"{c[0]:g} (all)" if np.allclose(c, c[0]) else "/".join(f"{v:g}" for v in c)
        q_s = f"{q[0]:.2f} (all)" if np.allclose(q, q[0]) else "/".join(f"{v:.2f}" for v in q)
        arcs = int(dd["precList"].shape[0]) if hasattr(dd["precList"], "shape") else len(dd["precList"])
        ts = dd.get("timeScale", 1)
        ts = 1 if ts is None else ts
        fam_rows.append(f"{fam} & {prob.n} & {prob.m} & {dd['SC']:g} & {c_s} & "
                        f"{q_s} & {TC.min():g}--{TC.max():g} & {arcs} & {ts} \\\\")
    with open(os.path.join(GEN, "families.tex"), "w", encoding="utf-8") as fh:
        fh.write("\\begin{tabular}{@{}lrrllllrr@{}}\\toprule\n")
        fh.write("Family & $n$ & $m$ & $SC$ & Cycle times $c_j$ & Demand shares $q_j$ & "
                 "$TC_i$ range & Arcs & Scale \\\\\n\\midrule\n")
        fh.write("\n".join(fam_rows))
        fh.write("\n\\bottomrule\\end{tabular}\n")

    # --- arm-level summary (Table 5) ---------------------------------------
    zero_med = {a: sum(1 for p in insts if abs(med[(p, a)]) < 1e-12) for a in algos}
    runs_best = {a: sum(1 for r in raw if r["algorithm"] == a
                        and abs(r["best"] - BK[r["instance"]]) < 1e-9) for a in algos}
    runs_best_111 = {a: sum(1 for r in raw if r["algorithm"] == a and r["instance"].startswith("t111")
                            and abs(r["best"] - BK[r["instance"]]) < 1e-9) for a in algos}
    feas_arm = {a: 100.0 * float(np.mean([r["feasible_rate"] for r in raw if r["algorithm"] == a]))
                for a in algos}
    n111 = sum(1 for r in raw if r["instance"].startswith("t111")) // len(algos)
    runs_per_arm = nruns // len(algos)

    with open(os.path.join(GEN, "arm_summary.tex"), "w", encoding="utf-8") as fh:
        fh.write("\\begin{tabular}{@{}llccccc@{}}\\toprule\n")
        fh.write("Arm & League & Mean rank & Zero-median inst. & Runs at best & "
                 "111-task runs at best & Feasible evals (\\%) \\\\\n\\midrule\n")
        for a in order_mr:
            mr = "\\textbf{" + f"{meanrank[a]:.2f}" + "}" if a == order_mr[0] else f"{meanrank[a]:.2f}"
            fh.write(f"{a} & {LEAGUE_OF[a]} & {mr} & {zero_med[a]} & "
                     f"{runs_best[a]}/{runs_per_arm} & "
                     f"{runs_best_111[a]}/{n111} & {feas_arm[a]:.1f}\\\\\n")
        fh.write("\\bottomrule\\end{tabular}\n")

    # --- ranking sensitivity table (median-rank vs mean RPD) ----------------
    best_ex = min(meanrank_ex111.values())
    with open(os.path.join(GEN, "alt_summary.tex"), "w", encoding="utf-8") as fh:
        fh.write("\\begin{tabular}{@{}lcccc@{}}\\toprule\n")
        fh.write("Arm & Mean rank (12 inst.) & Mean rank (excl.\\ t111) & "
                 "Mean RPD (\\%) & Position by mean RPD \\\\\n\\midrule\n")
        for a in order_mr:
            mr = f"{meanrank[a]:.2f}"
            if abs(meanrank[a] - min(meanrank.values())) < 1e-9:
                mr = "\\textbf{" + mr + "}"
            ex = f"{meanrank_ex111[a]:.2f}"
            if abs(meanrank_ex111[a] - best_ex) < 1e-9:
                ex = "\\textbf{" + ex + "}"
            rp = f"{arm_mean_rpd[a]:.3f}"
            if a == order_mrpd[0]:
                rp = "\\textbf{" + rp + "}"
            pos = f"{pos_mrpd[a]}"
            if a == order_mrpd[0]:
                pos = "\\textbf{1}"
            fh.write(f"{a} & {mr} & {ex} & {rp} & {pos} \\\\\n")
        fh.write("\\bottomrule\\end{tabular}\n")

    # --- family view: mean rank per family and runs at best per family ------
    FAM = {"t19": "TOneNine", "t22": "TTwoTwo", "t61": "TSixOne", "t111": "TOneOneOne"}
    fam_rank = {a: {} for a in algos}
    fam_runs = {a: {} for a in algos}
    for a in algos:
        for fam in FAM:
            ps = [p for p in insts if p.startswith(fam)]
            fam_rank[a][fam] = float(np.mean([rank_of[a][p] for p in ps]))
            fam_runs[a][fam] = sum(1 for r in raw if r["algorithm"] == a
                                   and r["instance"] in ps
                                   and abs(r["best"] - BK[r["instance"]]) < 1e-9)
    cols = ["t19", "t22", "t61", "t111"]
    best_col = {fam: min(fam_rank[a][fam] for a in algos) for fam in cols}
    spread_col = {fam: max(fam_rank[a][fam] for a in algos) - best_col[fam] for fam in cols}
    best_all = min(meanrank.values())
    with open(os.path.join(GEN, "family_ranks.tex"), "w", encoding="utf-8") as fh:
        fh.write("\\begin{tabular}{@{}lccccc@{}}\\toprule\n")
        fh.write("Arm & t19 & t22 & t61 & t111 & All \\\\\n\\midrule\n")
        for a in order_mr:
            cells = []
            for fam in cols:
                v = f"{fam_rank[a][fam]:.2f}"
                bold = (spread_col[fam] > 1e-9
                        and abs(fam_rank[a][fam] - best_col[fam]) < 1e-9)
                cells.append("\\textbf{" + v + "}" if bold else v)
            v = f"{meanrank[a]:.2f}"
            if abs(meanrank[a] - best_all) < 1e-9:
                v = "\\textbf{" + v + "}"
            fh.write(f"{a} & " + " & ".join(cells) + f" & {v}\\\\\n")
        fh.write("\\bottomrule\\end{tabular}\n")

    # --- median RPD matrix ---------------------------------------------------
    min_rpd = {p: min(med[(p, a)] for a in algos) for p in insts}
    max_rpd = {p: max(med[(p, a)] for a in algos) for p in insts}
    with open(os.path.join(GEN, "median_rpd.tex"), "w", encoding="utf-8") as fh:
        fh.write("\\begin{tabular}{@{}l" + "c" * len(insts) + "@{}}\\toprule\n")
        fh.write("Arm & " + " & ".join(esc(p) for p in insts) + " \\\\\n\\midrule\n")
        for a in order_mr:
            cells = []
            for p in insts:
                v = f"{med[(p, a)]:.3f}"
                bold = (max_rpd[p] - min_rpd[p] > 1e-9
                        and abs(med[(p, a)] - min_rpd[p]) < 1e-9)
                cells.append("\\textbf{" + v + "}" if bold else v)
            fh.write(f"{a} & " + " & ".join(cells) + "\\\\\n")
        fh.write("\\bottomrule\\end{tabular}\n")

    # --- per-arm timing summary (clean timers only) --------------------------
    with open(os.path.join(GEN, "timing_arm.tex"), "w", encoding="utf-8") as fh:
        fh.write("\\begin{tabular}{@{}lrrrrr@{}}\\toprule\n")
        fh.write("Arm & Runs & Total CPU (h) & Mean run (s) & Median run (s) & "
                 "Slowest run (s) \\\\\n\\midrule\n")
        for a in algos:
            ts = np.array([r["seconds"] for r in clean if r["algorithm"] == a], float)
            fh.write(f"{a} & {len(ts)} & {ts.sum() / 3600:.1f} & {ts.mean():.1f} & "
                     f"{np.median(ts):.1f} & {ts.max():.1f}\\\\\n")
        fh.write("\\bottomrule\\end{tabular}\n")

    # --- OCRA slack at the best-known layouts of the 61/111-task families ---
    peak = {}
    for fam in ("t61", "t111"):
        for thr in ("1.5", "2.0", "3.0"):
            p = f"{fam}_ocra{thr}"
            d = OCRAProblem(load_instance(p)).d
            vals = [peak_ocra_ratio(r["positions"], d) for r in raw
                    if r["instance"] == p and abs(r["best"] - BK[p]) < 1e-9
                    and r["positions"] is not None]
            peak[(fam, thr)] = max(vals)

    # HHO iteration limit T = max(1, (M - pop) // pop), pop = 50, M = 100 D.
    hho_it = {}
    for fam in ("t19", "t22", "t61", "t111"):
        p0 = next(p for p in insts if p.startswith(fam))
        rec = next(r for r in raw if r["instance"] == p0)
        hho_it[fam] = max(1, (int(rec["max_fes"]) - 50) // 50)

    # --- 111-task family: runs at best known per arm ------------------------
    at_best_111 = runs_best_111
    best_arm_111 = max(at_best_111, key=at_best_111.get)
    other = {a: v for a, v in at_best_111.items() if a != best_arm_111}
    next_arm_111 = max(other, key=other.get)
    best_algo = order_mr[0]
    worst_algo = order_mr[-1]

    # --- supplement figure blocks (all success/box plots except t111_ocra2.0)
    with open(os.path.join(GEN, "supp_figures.tex"), "w", encoding="utf-8") as fh:
        for p in insts:
            if p == "t111_ocra2.0":
                continue
            fh.write("\\begin{figure}[H]\\centering\n")
            fh.write(f"\\includegraphics[width=\\textwidth]{{convergence_box_{p}.png}}\n")
            fh.write(f"\\caption{{{esc(p)}: percentage of runs that have reached "
                     "the best-known cost by each evaluation checkpoint (left) and "
                     "distribution of final RPD over \\NSeeds{} runs (right).}\n")
            fh.write(f"\\label{{fig:supp_{p}}}\n\\end{{figure}}\n\n")

    def fmt_int(v):
        return f"{v:,}".replace(",", "{,}")

    def rng2(key):
        vals = [med_time[p] for p in insts if p.startswith(key)]
        return f"{min(vals):.0f}", f"{max(vals):.0f}"

    t19min, t19max = rng2("t19")
    t22min, t22max = rng2("t22")
    t61min, t61max = rng2("t61")
    t111min, t111max = rng2("t111")
    t111min_min = f"{min(med_time[p] for p in insts if p.startswith('t111')) / 60:.0f}"
    t111max_min = f"{max(med_time[p] for p in insts if p.startswith('t111')) / 60:.0f}"

    # ties in the ranking table
    tied_19 = min(sum(1 for a in algos if abs(rank_of[a][p] - 6.5) < 1e-9) for p in insts if p.startswith("t19"))
    tied_22_3 = sum(1 for a in algos if abs(rank_of[a]["t22_ocra3.0"] - 6.5) < 1e-9)
    tied_22_2 = sum(1 for a in algos if abs(rank_of[a]["t22_ocra2.0"] - 5.0) < 1e-9)

    macros = {
        "NRuns": fmt_int(nruns),
        "NInstances": str(len(insts)),
        "RunsPerInstance": str(nruns // len(insts)),
        "NAlgos": str(len(algos)),
        "NSeeds": str(len(seeds)),
        "CurvePoints": str(len(raw[0]["curve"])),
        "RecoveryFactor": f"{float(np.min(fr_vals)):.2f}" if max(fr_vals) == min(fr_vals) else f"{min(fr_vals):.2f}-{max(fr_vals):.2f}",
        "SeedFirst": str(seeds[0]),
        "SeedLast": str(seeds[-1]),
        "BudgetPerDim": str(int(round(raw[0]["max_fes"] / raw[0]["D"]))),
        "PopSize": "50",
        "TotalEvals": fmt_int(sum(r["max_fes"] for r in raw)),
        "TotalCpuHours": f"{cpu_hours:.1f}",
        "TotalCpuHoursAll": f"{cpu_hours_all:.1f}",
        "DroppedTimers": str(dropped),
        "CorruptTimerMeanHours": f"{corrupt_mean_h:.1f}",
        "CorruptTimerTotalHours": f"{corrupt_h:.1f}",
        "CorruptSeedFirst": str(corrupt_seeds[0]),
        "CorruptSeedLast": str(corrupt_seeds[-1]),
        "CorruptInstance": esc(corrupt_insts[0]),
        "CorruptAlgo": corrupt_algos[0],
        "TimeTOneNineMin": t19min, "TimeTOneNineMax": t19max,
        "TimeTTwoTwoMin": t22min, "TimeTTwoTwoMax": t22max,
        "TimeTSixOneMin": t61min, "TimeTSixOneMax": t61max,
        "TimeTOneOneOneMin": t111min, "TimeTOneOneOneMax": t111max,
        "TimeTOneOneOneMinMinutes": t111min_min,
        "TimeTOneOneOneMaxMinutes": t111max_min,
        "SlowestRunSeconds": f"{slowest['seconds']:.0f}",
        "SlowestRunRatio": f"{slow_ratio:.1f}",
        "SlowestRunSeed": str(slowest["seed"]),
        "SlowestRunAlgo": slowest["algorithm"],
        "RunsAllFeasible": str(sum(1 for r in raw if r["best_cost"] is not None)),
        "FeasRateMinPct": f"{100 * min(feas_rates):.1f}",
        "FeasRateMaxPct": f"{100 * max(feas_rates):.1f}",
        "FeasMeanPct": f"{100 * np.mean(feas_rates):.1f}",
        "FeasMedianPct": f"{100 * np.median(feas_rates):.1f}",
        "FeasMinInstance": esc(min(raw, key=lambda r: r["feasible_rate"])["instance"]),
        "FeasMinAlgo": min(raw, key=lambda r: r["feasible_rate"])["algorithm"],
        "FeasMinSeed": str(min(raw, key=lambda r: r["feasible_rate"])["seed"]),
        "LeagueH": f"{Hg:.3f}",
        "LeagueP": f"{pg:.3f}",
        "LeagueMeanRankLOne": f"{np.mean(g1):.2f}",
        "LeagueMeanRankLTwo": f"{np.mean(g2):.2f}",
        "LeagueMinP": f"{min_p:.3f}",
        "LeagueNSig": str(n_sig),
        "LeagueNDefined": str(n_defined),
        "LeagueNUndefined": str(n_undefined),
        "HolmSigPairs": str(sig_pairs),
        "HolmPairsMax": str(max_pairs),
        "HolmSigTOneNine": str(sig_fam["t19"]),
        "HolmSigTTwoTwo": str(sig_fam["t22"]),
        "HolmSigTSixOne": str(sig_fam["t61"]),
        "HolmSigTOneOneOne": str(sig_fam["t111"]),
        "HolmIncGWO": str(inc["GWO"]),
        "HolmIncABC": str(inc["ABC"]),
        "HolmIncDE": str(inc["DE"]),
        "HolmIncGA": str(inc["GA"]),
        "HolmIncHHO": str(inc["HHO"]),
        "HolmIncSA": str(inc["SA"]),
        "HolmIncTS": str(inc["TS"]),
        "HolmIncPSO": str(inc["PSO"]),
        "HolmIncMA": str(inc["MA"]),
        "HolmIncKDO": str(inc["KDO"]),
        "HolmIncWOA": str(inc["WOA"]),
        "HolmIncVNS": str(inc["VNS"]),
        "LeaguePooledSig": str(pooled_sig),
        "BestAlgoName": best_algo,
        "BestAlgoRank": f"{meanrank[best_algo]:.2f}",
        "WorstAlgoName": worst_algo,
        "WorstAlgoRank": f"{meanrank[worst_algo]:.2f}",
        "KDOrank": f"{meanrank['KDO']:.2f}",
        "GArank": f"{meanrank['GA']:.2f}",
        "FamilyTOneOneOneBestArm": best_arm_111,
        "FamilyTOneOneOneBestRuns": str(at_best_111[best_arm_111]),
        "FamilyTOneOneOneNextArm": next_arm_111,
        "FamilyTOneOneOneNextRuns": str(at_best_111[next_arm_111]),
        "HolmWinTopArm": max(win_count, key=win_count.get),
        "HolmWinTop": str(max(win_count.values())),
        "HolmSigPct": f"{100.0 * sig_pairs / max_pairs:.1f}",
        "RankSpread": f"{max(meanrank.values()) - min(meanrank.values()):.2f}",
        "TiedArmsTOneNine": str(tied_19),
        "TiedArmsTTwoTwo": str(tied_22_2),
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
        "RunsAtBestSA": str(runs_best["SA"]),
        "RunsAtBestTS": str(runs_best["TS"]),
        "RunsAtBestPSO": str(runs_best["PSO"]),
        "RunsAtBestHHO": str(runs_best["HHO"]),
        # --- ranking sensitivity and 111-task evidence (reviewer round 1) ---
        "FamRankOtherTOneOneOne": f"{fam_rank['PSO']['t111']:.2f}",
        "MeanRPTopArm": order_mrpd[0],
        "MeanRPTop": f"{arm_mean_rpd[order_mrpd[0]]:.2f}",
        "MeanRPHHO": f"{arm_mean_rpd['HHO']:.2f}",
        "MeanRPHHOPos": str(pos_mrpd['HHO']),
        "MeanRankExTOneOneOneHHO": f"{meanrank_ex111['HHO']:.2f}",
        "MeanRankExTOneOneOneTop": f"{best_ex:.2f}",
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
        "TOneOneOneHHOSuccMin": f"{min(succ111['HHO']):.0f}",
        "TOneOneOneHHOSuccMax": f"{max(succ111['HHO']):.0f}",
        "TOneOneOneSASuccMin": f"{min(succ111['SA']):.0f}",
        "TOneOneOneSASuccMax": f"{max(succ111['SA']):.0f}",
        "TOneOneOneHHOMeanRPDMin": f"{min(mean_rpd[(p, 'HHO')] for p in insts if p.startswith('t111')):.2f}",
        "TOneOneOneHHOMeanRPDMax": f"{max(mean_rpd[(p, 'HHO')] for p in insts if p.startswith('t111')):.2f}",
        "TOneOneOneSAMeanRPDMin": f"{min(mean_rpd[(p, 'SA')] for p in insts if p.startswith('t111')):.2f}",
        "TOneOneOneSAMeanRPDMax": f"{max(mean_rpd[(p, 'SA')] for p in insts if p.startswith('t111')):.2f}",
        "TOneOneOneNextCost": f"{next_cost_111:g}",
        "TOneOneOneStepCost": f"{next_cost_111 - BK['t111_ocra2.0']:g}",
        "HHOsigTOneOneOnevsSA": str(opp111["SA"]),
        "HHOsigTOneOneOnevsWOA": str(opp111["WOA"]),
        "HHOsigTOneOneOnevsPSO": str(opp111["PSO"]),
        "HHOsigTOneOneOnevsTS": str(opp111["TS"]),
        "TOneNinePerfectOneFive": str(t19_perfect["1.5"]),
        "TOneNinePerfectTwo": str(t19_perfect["2.0"]),
        "TOneNinePerfectThree": str(t19_perfect["3.0"]),
        "TOneNineSuccMin": f"{min(min(v) for v in t19_succ.values()):.1f}",
        "TOneNineSuccMax": f"{max(max(v) for v in t19_succ.values()):.1f}",
        "GapProfHHOHalf": f"{gap_prof[0.5]:.2f}",
        "GapProfHHOTwo": f"{gap_prof[2.0]:.2f}",
        "TOneOneOneOffCost": f"{off_cost_111:g}",
        "TOneOneOneOffRuns": str(off_runs_111),
        "TOneOneOneOffRPD": f"{100.0 * (off_cost_111 - BK['t111_ocra2.0']) / BK['t111_ocra2.0']:.3f}",
        "TOneOneOneSuccTwoHHO": f"{succ111['HHO'][1]:.0f}",
        "TOneOneOneSuccTwoSA": f"{succ111['SA'][1]:.0f}",
        "TOneOneOneSuccTwoPSO": f"{succ111['PSO'][1]:.0f}",
        "TOneOneOneSuccTwoWOA": f"{succ111['WOA'][1]:.0f}",
        "GapProfSAHalf": f"{gap_prof_all['SA'][0.5]:.2f}",
        "GapProfSATwo": f"{gap_prof_all['SA'][2.0]:.2f}",
        "GapProfPSOHalf": f"{gap_prof_all['PSO'][0.5]:.2f}",
        "GapProfPSOTwo": f"{gap_prof_all['PSO'][2.0]:.2f}",
        "GapProfKDOHalf": f"{gap_prof_all['KDO'][0.5]:.2f}",
        "GapProfKDOTwo": f"{gap_prof_all['KDO'][2.0]:.2f}",
    }
    # best-known costs per instance (for the ergonomic-threshold discussion)
    thr_key = {"1.5": "OneFive", "2.0": "Two", "3.0": "Three"}
    for p in insts:
        fam, thr = p.split("_ocra")
        macros[f"BKCost{FAM[fam]}{thr_key[thr]}"] = f"{BK[p]:g}"
    # count of instances on which the arm attains the best median RPD
    profile_best = {a: sum(1 for p in insts if abs(med[(p, a)] - min_rpd[p]) < 1e-9)
                    for a in algos}
    macros["ProfileBestMax"] = str(max(profile_best.values()))
    for a in algos:
        macros[f"ZeroMedian{a}"] = str(zero_med[a])
        macros[f"RunsAtBest{a}"] = str(runs_best[a])
        macros[f"FeasMean{a}"] = f"{feas_arm[a]:.1f}"
        macros[f"HolmWin{a}"] = str(win_count[a])
        macros[f"HolmLoss{a}"] = str(inc[a] - win_count[a])
        macros[f"ProfileBest{a}"] = str(profile_best[a])
        for fam, fk in FAM.items():
            macros[f"FamRank{a}{fk}"] = f"{fam_rank[a][fam]:.2f}"
            macros[f"RunsAtBest{a}{fk}"] = str(fam_runs[a][fam])
    # overwrite the explicit short aliases with the same generated values
    macros["RunsAtBestSA"] = str(runs_best["SA"])
    macros["RunsAtBestTS"] = str(runs_best["TS"])
    macros["RunsAtBestPSO"] = str(runs_best["PSO"])
    macros["RunsAtBestHHO"] = str(runs_best["HHO"])

    with open(os.path.join(GEN, "numbers.tex"), "w", encoding="utf-8") as fh:
        fh.write("% === auto-generated by paper/build_numbers.py; do not edit ===\n")
        for k, v in macros.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    for k, v in macros.items():
        print(f"{k:28s} {v}")
    print(f"instances table -> {os.path.join(GEN, 'instances.tex')}")
    print(f"arm summary     -> {os.path.join(GEN, 'arm_summary.tex')}")


if __name__ == "__main__":
    main()
