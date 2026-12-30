"""League experiment driver: instances x algorithms x seeds -> raw results.

Design notes
------------
* **Common random numbers.**  Every arm is started from the *same*
  ``rng(seed, 'twister')`` stream for a given seed, so with seed 1 all
  twelve arms open on an identical initial pool (the proposal's
  "same initPool" condition).  Divergence after that is the algorithm's
  own doing.
* **Identical budget.**  ``max_fes = NFE_PER_DIM * D`` with ``D = n*m``,
  counted once, centrally, by the EDA ``Counter`` -- no algorithm may
  spend more evaluations than another (reviewer issue 3 of the companion
  paper).
* **Raw first, analysis later.**  Everything is appended to a single
  pickle; every table and figure in the paper is regenerated from it, so
  no number in the manuscript is hand-typed (reviewer issue 1).
* Resumable: completed (instance, algorithm, seed) triples are skipped.

Usage::

    py -3 run_experiments.py --seeds 5 --budget 200 --workers 8
    py -3 run_experiments.py --instances ocra2.0 --seeds 30
"""

import argparse
import itertools
import os
import pickle
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from ocra.problem import OCRAProblem
from league import ORDER, REGISTRY, LEAGUE_OF, call, rng_for

# ------------------------------------------------------------------ config
# Two experimental factors:
#   * instance family  -- 19 / 22 / 61 / 111 tasks (the four Data.m ports);
#   * constraint tightness -- OCRA_max in {1.5, 2.0, 3.0}; 2.0 is the value
#     used by every published report and by the GAMS models.
# NOTE: on the 61- and 111-task families the OCRA bound is slack at the
# best-known layouts at all three thresholds (the best-known cost does not
# respond to the threshold), so trade-off claims are only testable on the
# 19- and 22-task families.  The driver still runs all four: the non-result
# on 61/111 is itself evidence and must be reported, not hidden.
INSTANCES = {}
for _sz, _loader in (("19", "load_data19"), ("22", "load_data22"),
                     ("61", "load_data61"), ("111", "load_data111")):
    for _oc in (1.5, 2.0, 3.0):
        INSTANCES[f"t{_sz}_ocra{_oc}"] = dict(size=_sz, ocra_max=_oc)
RAW_PATH = os.path.join(HERE, "results", "raw.pkl")
NFE_PER_DIM = 100          # evaluations per decision variable (chosen by the calibration pilot)
SEEDS = tuple(range(1, 31))


def load_instance(name):
    spec = INSTANCES[name]
    import ocra
    loader = getattr(ocra, f"load_data{spec['size']}")
    return loader(ocra_max=spec["ocra_max"])


# ------------------------------------------------------------------ worker
def run_one(task):
    """(instance, algorithm, seed) -> one raw record."""
    inst, algo, seed, nfe_per_dim = task
    data = load_instance(inst)
    prob = OCRAProblem(data)
    max_fes = int(round(nfe_per_dim * prob.D))
    t0 = time.perf_counter()
    best, bx, curve = call(algo, prob, rng_for(seed), prob.D, max_fes,
                           REGISTRY[algo]["pop"])
    seconds = time.perf_counter() - t0
    cost, positions = prob.layout(bx) if bx is not None else (None, None)
    return dict(instance=inst, algorithm=algo, league=LEAGUE_OF[algo],
                seed=seed, D=prob.D, max_fes=max_fes,
                best=float(best), best_cost=(None if cost is None else float(cost)),
                curve=[float(v) for v in curve],
                seconds=float(seconds), n_evals=prob.n_calls,
                n_feasible=prob.n_feasible,
                feasible_rate=float(prob.feasible_rate()),
                positions=(None if positions is None else positions.astype(int).tolist()))


# ------------------------------------------------------------------ driver
def main():
    ap = argparse.ArgumentParser(description="OCRA league experiment driver")
    ap.add_argument("--instances", nargs="+", default=list(INSTANCES),
                    choices=list(INSTANCES))
    ap.add_argument("--algorithms", nargs="+", default=list(ORDER),
                    choices=list(ORDER))
    ap.add_argument("--seeds", type=int, default=len(SEEDS),
                    help="use seeds 1..N")
    ap.add_argument("--budget", type=int, default=NFE_PER_DIM,
                    help="evaluations per decision variable (D = n*m)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--tag", default="", help="suffix for the output file")
    args = ap.parse_args()

    seeds = SEEDS[: args.seeds]
    tasks = [(i, a, s, args.budget)
             for i, a, s in itertools.product(args.instances, args.algorithms, seeds)]

    os.makedirs(os.path.dirname(RAW_PATH), exist_ok=True)
    out_path = RAW_PATH if not args.tag else RAW_PATH.replace(
        ".pkl", f"_{args.tag}.pkl")

    done = set()
    records = []
    if os.path.exists(out_path):
        with open(out_path, "rb") as fh:
            records = pickle.load(fh)
        done = {(r["instance"], r["algorithm"], r["seed"]) for r in records}
        print(f"resuming: {len(records)} records already present")

    todo = [t for t in tasks if (t[0], t[1], t[2]) not in done]
    print(f"instances={args.instances}  algorithms={len(args.algorithms)}  "
          f"seeds={seeds[0]}..{seeds[-1]}  budget={args.budget}*D  "
          f"tasks={len(tasks)} (todo {len(todo)})  workers={args.workers}")

    D = load_instance(args.instances[0])["t"].shape
    nvar = D[0] * D[1]
    est = len(todo) * args.budget * nvar * 0.0074 / max(1, args.workers)
    print(f"estimated wall time ~ {est/60:.1f} min "
          f"(decoder measured at 7.4 ms/evaluation)\n")

    t0 = time.perf_counter()
    if args.workers <= 1:
        for k, rec in enumerate(todo, 1):
            records.append(run_one(rec))
            _report(k, len(todo), records[-1], t0)
    else:
        with Pool(processes=args.workers) as pool:
            for k, rec in enumerate(pool.imap_unordered(run_one, todo, chunksize=1), 1):
                records.append(rec)
                _report(k, len(todo), rec, t0)
                if k % 10 == 0:
                    _save(records, out_path)

    _save(records, out_path)
    # Tagged runs write results/raw_<tag>.pkl; when the full grid is done,
    # also write the canonical results/raw.pkl that analysis_ocra.py reads
    # by default (only on a complete grid, never on a partial file).
    if out_path != RAW_PATH and len(records) == len(tasks):
        _save(records, RAW_PATH)
        print(f"complete grid -> also saved {RAW_PATH}")
    print(f"\ndone in {(time.perf_counter()-t0)/60:.1f} min -> {out_path}")
    print(f"{len(records)} records, "
          f"{len({(r['instance'], r['algorithm']) for r in records})} "
          f"instance x algorithm cells")


def _report(k, total, rec, t0):
    el = time.perf_counter() - t0
    rate = k / max(el, 1e-9)
    eta = (total - k) / max(rate, 1e-9)
    print(f"[{k:4d}/{total}] {rec['instance']:8s} {rec['algorithm']:4s} "
          f"seed {rec['seed']:2d}  best={rec['best']:9.1f} "
          f"feas={100*rec['feasible_rate']:3.0f}%  {rec['seconds']:6.1f}s  "
          f"ETA {eta/60:5.1f} min", flush=True)


def _save(records, path):
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(records, fh)
    os.replace(tmp, path)


if __name__ == "__main__":
    main()
