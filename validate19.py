"""Validate data19.py against the published report for New19Tasks.

Parses the ASSIGNMENT MATRIX (and the MODEL BREAKDOWN / OCRA BY STATION
tables) out of results_OCRA2_seed1/report.txt, rebuilds the position
matrix ``p``, and recomputes the totals with validate_start().
"""

import os
import re
import sys

import numpy as np

from ocra.core import prepare_line, validate_start
from ocra.data19 import load_data19

REPORT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      r"..\Dr.MoodiFiles\New19Tasks\results_OCRA2_seed1\report.txt")
REPORT = os.path.normpath(REPORT)


def parse_report(path):
    with open(path, "r") as f:
        lines = f.read().splitlines()

    out = {"lines": lines}

    # ---- ASSIGNMENT MATRIX -------------------------------------------
    i = next(k for k, s in enumerate(lines) if "ASSIGNMENT MATRIX" in s)
    hdr = next(k for k in range(i, len(lines))
               if re.match(r"^\s*Task\s+M1\s+M2\s+M3\s*$", lines[k]))
    rows = []
    for k in range(hdr + 1, len(lines)):
        s = lines[k]
        if not s.strip():
            break
        parts = s.split()
        if not parts or not parts[0].lstrip("-").isdigit():
            break
        rows.append([int(x) for x in parts[1:]])
    out["p"] = np.array(rows, dtype=float)

    # ---- scalars from the header block --------------------------------
    def grab(pat):
        s = next(s for s in lines[:hdr] if re.search(pat, s))
        return float(re.search(r"=\s*([0-9.]+)", s).group(1))

    out["nStations"] = int(grab(r"^Stations\s+="))
    out["total_cost"] = grab(r"^Total cost\s+=")

    # ---- MODEL BREAKDOWN: per-model per-station work, in minutes ------
    work = {}
    k = 0
    while k < len(lines):
        mm = re.match(r"^\s*MODEL\s+(\d+)\s+\|", lines[k])
        if mm:
            j = int(mm.group(1)) - 1
            st = next(x for x in range(k + 1, len(lines))
                      if lines[x].strip().startswith("Station"))
            for r in range(st + 1, len(lines)):
                s = lines[r]
                if not s.strip() or s.lstrip().startswith("="):
                    break
                parts = s.split()
                if not parts or not parts[0].startswith("S"):
                    break
                work[(int(parts[0][1:]) - 1, j)] = float(parts[1])
            k = r
        k += 1
    out["work"] = work

    # ---- OCRA BY STATION: ATA / RTA ratios ---------------------------
    ocra = {}
    k = next((x for x, s in enumerate(lines) if "OCRA BY STATION" in s), None)
    if k is not None:
        hdr2 = next(x for x in range(k, len(lines)) if lines[x].strip().startswith("Station"))
        for r in range(hdr2 + 1, len(lines)):
            s = lines[r]
            m2 = re.match(r"^\s*S(\d+)\s+([0-9.]+)\s+([0-9.]+)", s)
            if not m2:
                break
            ocra[int(m2.group(1)) - 1] = (float(m2.group(2)), float(m2.group(3)))
    out["ocra"] = ocra
    return out


def main():
    rep = parse_report(REPORT)
    p = rep["p"]

    d = prepare_line(load_data19(ocra_max=2.0))
    res = validate_start(p, d)

    failures = []

    def check(label, got, want, tol=1e-9):
        ok = abs(got - want) <= tol
        print("  %-38s got %-12s want %-12s %s"
              % (label, "%.6f" % got, "%.6f" % want, "OK" if ok else "MISMATCH"))
        if not ok:
            failures.append(label)

    print("Parsed report: %d tasks x %d models, matrix shape %s"
          % (p.shape[0], p.shape[1], p.shape))
    assert p.shape == (19, 3), "Bad assignment matrix shape."

    print("Cost / stations:")
    check("total cost", res["cost"], 170.0)
    check("total cost vs report", res["cost"], rep["total_cost"])
    check("nStations", float(res["nStations"]), float(rep["nStations"]))
    check("nStations == 6", float(res["nStations"]), 6.0)

    # ---- per-model per-station workload breakdown (minutes) -----------
    if rep["work"]:
        print("Model breakdown (workload, minutes):")
        for (k, j), want in sorted(rep["work"].items()):
            got = float(res["time"][k, j])
            check("model %d station %d" % (j + 1, k + 1), got, want, tol=1e-9)
    else:
        print("  (no MODEL BREAKDOWN table found -- skipped)")

    # ---- OCRA ratios per station --------------------------------------
    if rep["ocra"]:
        print("OCRA by station (ATA/RTA):")
        for k, (wr, wl) in sorted(rep["ocra"].items()):
            for limb, want in (("R", wr), ("L", wl)):
                rt = res["RTA"][k, limb_index(limb)]
                got = float(res["ATA"][k, limb_index(limb)] / rt) if rt > 0 else float("nan")
                check("station %d %s" % (k + 1, limb), got, want, tol=1e-5)

    print()
    if failures:
        print("FAIL: %d mismatch(es): %s" % (len(failures), ", ".join(failures)))
        return 1
    print("PASS: cost=170.0, nStations=6, all report figures reproduced.")
    return 0


def limb_index(name):
    return {"R": 0, "L": 1}[name]


if __name__ == "__main__":
    sys.exit(main())
