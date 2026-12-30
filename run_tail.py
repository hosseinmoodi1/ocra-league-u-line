"""Finish the few missing (instance, algorithm, seed) records of the main grid.

Loads results/raw_main.pkl, finds missing cells, runs them and writes
results/raw_tail.pkl.  Merge step is separate (merge_tail.py).
"""
import itertools
import os
import pickle
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from run_experiments import INSTANCES, SEEDS, run_one, _save

RAW_MAIN = os.path.join(HERE, "results", "raw_main.pkl")
RAW_TAIL = os.path.join(HERE, "results", "raw_tail.pkl")
BUDGET = 100


def main():
    with open(RAW_MAIN, "rb") as fh:
        records = pickle.load(fh)
    done = {(r["instance"], r["algorithm"], r["seed"]) for r in records}
    algos = list(dict.fromkeys(r["algorithm"] for r in records))
    todo = [(i, a, s, BUDGET)
            for i, a, s in itertools.product(list(INSTANCES), algos, SEEDS)
            if (i, a, s) not in done]
    print(f"raw_main={len(records)} missing={len(todo)}", flush=True)
    for t in todo:
        print("  missing:", t, flush=True)

    out = []
    if os.path.exists(RAW_TAIL):
        with open(RAW_TAIL, "rb") as fh:
            out = pickle.load(fh)
        d2 = {(r["instance"], r["algorithm"], r["seed"]) for r in out}
        todo = [t for t in todo if (t[0], t[1], t[2]) not in d2]
        print(f"resume tail: {len(out)} present, {len(todo)} to do", flush=True)

    t0 = time.perf_counter()
    if len(todo) <= 1:
        for k, t in enumerate(todo, 1):
            rec = run_one(t)
            out.append(rec)
            _save(out, RAW_TAIL)
            print(f"[{k}/{len(todo)}] {t[0]} {t[1]} seed {t[2]} "
                  f"best={rec['best']:.1f} {rec['seconds']:.1f}s", flush=True)
    else:
        with Pool(processes=min(7, len(todo))) as pool:
            for k, rec in enumerate(pool.imap_unordered(run_one, todo, chunksize=1), 1):
                out.append(rec)
                _save(out, RAW_TAIL)
                el = time.perf_counter() - t0
                print(f"[{k}/{len(todo)}] {rec['instance']} {rec['algorithm']} "
                      f"seed {rec['seed']} best={rec['best']:.1f} "
                      f"{rec['seconds']:.1f}s elapsed={el/60:.1f}min", flush=True)
    print(f"tail done: {len(out)} records -> {RAW_TAIL}", flush=True)


if __name__ == "__main__":
    main()
