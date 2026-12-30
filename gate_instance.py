"""End-to-end gate for any ported instance: decoder <-> validator <-> GA.

Usage:  py -3 gate_instance.py 19|61|111 [seeds]

Checks
  1. random chromosomes: every decoder-feasible layout re-validates with
     equal cost, and time_used is reported in minutes (<= c);
  2. the baseline GA reaches the published optimum from report.txt.
"""
import sys, time
import numpy as np

sys.path.insert(0, r"D:\ST\Mahmood Kazemi\ocra_league")
from ocra import (load_data19, load_data61, load_data111, prepare_line,
                  ga_decoder, validate_start)
from ocra.ga import run_ga

TARGETS = {"19": (170.0, 6), "61": (401.0, 9), "111": (1615.0, 16)}


def main():
    key = sys.argv[1] if len(sys.argv) > 1 else "19"
    seeds = tuple(int(s) for s in sys.argv[2:]) or (1, 2, 3)
    loader = {"19": load_data19, "61": load_data61, "111": load_data111}[key]
    target, stations = TARGETS[key]

    data = loader(ocra_max=2.0)
    n, m = data["t"].shape
    print(f"instance: {n} tasks x {m} models, timeScale={data.get('timeScale')}")

    d = prepare_line(data)
    rng = np.random.RandomState(7)
    n_ok = n_bad = 0
    for _ in range(500):
        s, ok = ga_decoder(rng.random_sample((n, m)), d)
        if not ok:
            n_bad += 1
            continue
        n_ok += 1
        v = validate_start(s["station_model"], d)
        assert abs(v["cost"] - s["cost"]) < 1e-9, (v["cost"], s["cost"])
        assert np.all(s["time_used"] <= d["c"][None, :] + 1e-9)
        assert s["nStations"] >= 1
    print(f"decoder/validator: {n_ok} feasible, {n_bad} infeasible -- consistent")

    for seed in seeds:
        t0 = time.perf_counter()
        b = run_ga(data, pop_size=50, n_gen=200, seed=seed)
        hit = "<== TARGET REACHED" if b["cost"] <= target else ""
        print(f"seed {seed}: best={b['cost']:.0f} stations="
              f"{b['solution']['nStations']} gen={b['gen_to_best']:3d} "
              f"({time.perf_counter()-t0:.1f}s) {hit}")


if __name__ == "__main__":
    main()
