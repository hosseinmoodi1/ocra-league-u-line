"""Merge results/raw_main.pkl with results/raw_tail.pkl into results/raw.pkl.

Only writes when the full grid is present: 12 instances x 12 algorithms
x 30 seeds = 4320 unique (instance, algorithm, seed) keys.
"""
import itertools
import os
import pickle
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return []
    with open(p, "rb") as fh:
        return pickle.load(fh)


def main():
    recs = load("raw_main.pkl") + load("raw_tail.pkl")
    keys = {}
    for r in recs:
        keys[(r["instance"], r["algorithm"], r["seed"])] = r
    merged = list(keys.values())
    print(f"raw_main={len(load('raw_main.pkl'))} raw_tail={len(load('raw_tail.pkl'))} "
          f"merged={len(merged)} unique={len(keys)}")

    insts = [f"t{s}_ocra{o}" for s in ("19", "22", "61", "111")
             for o in (1.5, 2.0, 3.0)]
    algos = sorted({r["algorithm"] for r in merged})
    missing = [(i, a, s) for i, a, s in itertools.product(insts, algos, range(1, 31))
               if (i, a, s) not in keys]
    print(f"instances={len(insts)} algorithms={len(algos)} missing={len(missing)}")
    if missing:
        for m in missing[:20]:
            print("  still missing:", m)
        raise SystemExit("grid not complete - raw.pkl NOT written")
    if len(merged) != 4320:
        raise SystemExit(f"unexpected count {len(merged)} - raw.pkl NOT written")

    tmp = os.path.join(RES, "raw.pkl.tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(merged, fh)
    os.replace(tmp, os.path.join(RES, "raw.pkl"))
    shutil.copyfile(os.path.join(RES, "raw.pkl"), os.path.join(RES, "raw_main.pkl"))
    print("raw.pkl written (4320 records) and raw_main.pkl updated")


if __name__ == "__main__":
    main()
