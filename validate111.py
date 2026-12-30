"""Independent validation of the 111-task instance against the published report.

Recomputes the solution in New111Tasks/results_OCRA2_seed1/report.txt from the
assignment matrix alone (no decoder involved): cost, station count, per-model
per-station workloads and the OCRA-by-station table must all reproduce.
"""

import re
import sys
from pathlib import Path

import numpy as np

from ocra.core import prepare_line, validate_start
from ocra.data111 import load_data111

REPORT = Path(r"D:\ST\Mahmood Kazemi\Dr.MoodiFiles\New111Tasks"
              r"\results_OCRA2_seed1\report.txt")

N_TASKS = 111
N_MODELS = 5
REPORT_COST = 1615.0
REPORT_STATIONS = 16


def parse_report(text):
    """Return (p, work, ocra) parsed from report.txt."""
    lines = text.splitlines()

    # ---- ASSIGNMENT MATRIX ------------------------------------------------
    p = None
    for i, ln in enumerate(lines):
        if ln.startswith("ASSIGNMENT MATRIX"):
            hdr = i + 1
            assert re.match(r"Task\s+M1\s+M2\s+M3\s+M4\s+M5", lines[hdr]), lines[hdr]
            rows = []
            for ln2 in lines[hdr + 1:]:
                toks = ln2.split()
                if len(toks) != N_MODELS + 1 or not all(re.fullmatch(r"-?\d+", tk) for tk in toks):
                    break
                rows.append([int(tk) for tk in toks])
            p = np.array(rows, dtype=float)
            break
    assert p is not None, "ASSIGNMENT MATRIX not found"
    assert p.shape == (N_TASKS, N_MODELS + 1), p.shape
    assert np.array_equal(p[:, 0], np.arange(1, N_TASKS + 1)), "bad task IDs"
    p = p[:, 1:]                      # drop the leading task-ID column
    assert np.all(p >= 0)

    # ---- MODEL BREAKDOWN (per-model per-station work, minutes) ------------
    work = [[None] * REPORT_STATIONS for _ in range(N_MODELS)]
    model = None
    for ln in lines:
        mm = re.match(r"MODEL\s+(\d+)\s+\|", ln)
        if mm:
            model = int(mm.group(1)) - 1
            continue
        ms = re.match(r"\sS(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)%", ln)
        if ms and model is not None:
            work[model][int(ms.group(1)) - 1] = float(ms.group(2))

    # ---- OCRA BY STATION --------------------------------------------------
    ocra = None
    for i, ln in enumerate(lines):
        if ln.startswith("OCRA BY STATION"):
            rows = []
            for ln2 in lines[i + 1:]:
                ms = re.match(r"\sS(\d+)\s+([\d.]+)\s+([\d.]+)\s+"
                              r"([\d.]+)\s+([\d.]+)", ln2)
                if ms:
                    rows.append([float(ms.group(k)) for k in (2, 3)])
                elif rows:
                    break
            ocra = np.array(rows, dtype=float)
            break

    for j in range(N_MODELS):
        for k in range(REPORT_STATIONS):
            assert work[j][k] is not None, f"missing workload M{j+1} S{k+1}"
    return p, work, ocra


def main():
    text = REPORT.read_text(encoding="utf-8", errors="replace")
    p, work, ocra = parse_report(text)

    data = load_data111(ocra_max=2.0)
    d = prepare_line(data)
    v = validate_start(p, d)

    ok = True

    def check(name, got, want, tol=0.0):
        nonlocal ok
        good = abs(float(got) - float(want)) <= tol
        ok &= good
        print(f"  [{'OK ' if good else 'FAIL'}] {name}: got {got!r}, want {want!r}")

    check("cost", v["cost"], REPORT_COST)
    check("nStations", float(v["nStations"]), float(REPORT_STATIONS))

    # per-model per-station workload breakdown (minutes)
    for j in range(N_MODELS):
        for k in range(REPORT_STATIONS):
            check(f"workload M{j + 1} S{k + 1}", v["time"][k, j], work[j][k], tol=1e-6)

    # OCRA-by-station table (ratio, 5 decimals in the report)
    if ocra is not None:
        got = v["ATA"] / np.where(v["RTA"] > 0, v["RTA"], np.nan)
        for k in range(REPORT_STATIONS):
            for r, lab in ((0, "R"), (1, "L")):
                check(f"OCRA S{k + 1} {lab}", got[k, r], ocra[k, r], tol=5e-5)

    print("RESULT:", "PASS" if ok else "FAIL")
    assert ok, "validation against report.txt failed"
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
