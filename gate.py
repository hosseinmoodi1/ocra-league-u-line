"""Validation gates for the Python port of the OCRA decoder.

G1  Independent recomputation of the published solution.
    The assignment matrix printed in New22Tasks/results_OCRA2_seed1/report.txt
    is fed straight to validate_start().  Cost, station workloads and the
    OCRA peaks must match the report exactly.  This exercises prepare_line,
    u_side and validate_start without going through the decoder.

G2  Decoder / validator consistency.
    For random chromosomes, whenever ga_decoder() reports ok=True the
    independently written validate_start() must accept the same assignment
    with the same cost.

G3  End-to-end GA reproduction.
    The baseline GA must reach cost 226 (the published optimum for seed 1,
    population 50, 200 generations).
"""

import sys
import numpy as np

from ocra import load_data22, prepare_line, ga_decoder, validate_start
from ocra.ga import run_ga

# Assignment matrix from report.txt (0 = task absent in that model).
REPORT_P = np.array([
    [1, 1, 1, 1], [2, 2, 1, 1], [1, 1, 1, 1], [0, 0, 2, 2],
    [3, 3, 3, 3], [3, 3, 3, 3], [6, 0, 0, 6], [4, 4, 4, 4],
    [7, 6, 7, 0], [4, 4, 4, 0], [7, 5, 6, 0], [7, 7, 0, 7],
    [8, 0, 8, 8], [8, 8, 0, 8], [0, 8, 0, 8], [0, 0, 4, 4],
    [6, 6, 6, 6], [0, 7, 7, 7], [0, 5, 5, 5], [5, 0, 5, 5],
    [2, 2, 2, 2], [1, 1, 1, 1]], dtype=float)

# MODEL BREAKDOWN workloads, minutes, [model][station]
REPORT_WORK = [
    [7.0, 16.0, 16.0, 14.0, 11.0, 16.0, 16.0, 15.0],
    [7.0, 16.0, 16.0, 14.0, 15.0, 15.0, 14.0, 12.0],
    [18.0, 16.0, 16.0, 19.0, 18.0, 17.0, 18.0, 7.0],
    [18.0, 16.0, 16.0, 16.0, 18.0, 16.0, 14.0, 19.0],
]
REPORT_PEAK_R, REPORT_PEAK_L = 1.85969, 1.01115
REPORT_COST = 226.0
REPORT_STATIONS = 8


def g1_report_reproduction():
    data = load_data22(ocra_max=2.0)
    d = prepare_line(data)
    v = validate_start(REPORT_P, d)
    ok = True

    def check(name, got, want, tol=0.0):
        nonlocal ok
        good = abs(got - want) <= tol
        ok &= good
        print(f"  [{'OK ' if good else 'FAIL'}] {name}: got {got!r}, want {want!r}")

    check("cost", v["cost"], REPORT_COST)
    check("nStations", float(v["nStations"]), float(REPORT_STATIONS))
    for j in range(4):
        for k in range(REPORT_STATIONS):
            check(f"workload M{j+1} S{k+1}", v["time"][k, j], REPORT_WORK[j][k])
    peak_r = np.nanmax(v["ATA"][:, 0] / np.where(v["RTA"][:, 0] > 0, v["RTA"][:, 0], np.nan))
    peak_l = np.nanmax(v["ATA"][:, 1] / np.where(v["RTA"][:, 1] > 0, v["RTA"][:, 1], np.nan))
    check("peak OCRA R", peak_r, REPORT_PEAK_R, tol=5e-5)
    check("peak OCRA L", peak_l, REPORT_PEAK_L, tol=5e-5)
    return ok


def g2_decoder_consistency(n_trials=3000, seed=12345):
    rng = np.random.default_rng(seed)
    data = load_data22(ocra_max=2.0)
    d = prepare_line(data)
    n, m = data["t"].shape
    accepted = 0
    for _ in range(n_trials):
        chrom = rng.random((n, m))
        s, ok = ga_decoder(chrom, d)
        if not ok:
            continue
        accepted += 1
        v = validate_start(s["station_model"], d)
        assert abs(v["cost"] - s["cost"]) <= data["tol"], (
            f"cost mismatch: decoder {s['cost']} vs validator {v['cost']}")
        assert v["nStations"] == s["nStations"]
    print(f"  [OK ] {accepted}/{n_trials} decoded solutions independently re-validated")
    return accepted > 0


def g3_ga_reproduction():
    data = load_data22(ocra_max=2.0)
    best = run_ga(data, pop_size=50, n_gen=200, seed=1)
    print(f"  [{'OK ' if best['cost'] <= REPORT_COST else 'FAIL'}] "
          f"GA best cost {best['cost']} (target <= {REPORT_COST}), "
          f"gen {best['gen_to_best']}, {best['seconds']:.2f}s")
    return best["cost"] <= REPORT_COST


if __name__ == "__main__":
    print("G1  report.txt reproduction")
    g1 = g1_report_reproduction()
    print("G2  decoder / validator consistency")
    g2 = g2_decoder_consistency()
    print("G3  GA reproduction (seed 1, pop 50, 200 gen)")
    g3 = g3_ga_reproduction()
    print()
    print("RESULT:", "ALL GATES PASSED" if (g1 and g2 and g3) else "GATE FAILURE")
    sys.exit(0 if (g1 and g2 and g3) else 1)
