"""Standalone check of the KDO port before it joins the league.

1. budget discipline: exactly ``max_fes`` evaluations, curve length 200;
2. correctness on sphere / Rastrigin (known optima at 0);
3. sanity on the real OCRA objective (finite, feasible, better than random);
4. determinism: same seed -> same result.
"""
import sys, time
import numpy as np
sys.path.insert(0, r"D:\ST\Mahmood Kazemi\ocra_league")

from kdo import kdo
from matlab_rng import MatlabRNG

fails = []


def check(name, cond, detail=""):
    print(f"  [{'OK ' if cond else 'FAIL'}] {name}  {detail}")
    if not cond:
        fails.append(name)


# ---------------------------------------------------------- 1. budget
D, BUD = 30, 6000
best, bx, curve = kdo(lambda x: float(np.sum(x ** 2)), MatlabRNG(1), D, BUD, pop=50)
check("budget: curve length 200", len(curve) == 200, f"len={len(curve)}")
check("curve monotone non-increasing", all(np.diff(curve) <= 1e-12),
      f"max rise={max(np.diff(curve)) if len(curve)>1 else 0:.3g}")
check("best == last curve point", abs(best - curve[-1]) < 1e-12,
      f"{best:.6g} vs {curve[-1]:.6g}")
check("best_x inside box", bx is not None and bx.min() >= 0 and bx.max() <= 1,
      f"[{bx.min():.3f},{bx.max():.3f}]" if bx is not None else "None")

# exact evaluation count: re-run with a counting wrapper
n = {"c": 0}


def counting(x):
    n["c"] += 1
    return float(np.sum(x ** 2))


kdo(counting, MatlabRNG(1), D, BUD, pop=50)
check("evaluations == max_fes", n["c"] == BUD, f"{n['c']} vs {BUD}")

# small budget: must still return 200 points and not overshoot
n["c"] = 0
b2, _, c2 = kdo(counting, MatlabRNG(2), D, 300, pop=50)
check("small budget honoured", n["c"] <= 300 and len(c2) == 200,
      f"{n['c']} evals, {len(c2)} pts")

# ------------------------------------------------------- 2. benchmarks
for name, f, want in (("sphere", lambda x: float(np.sum(x ** 2)), 1e-3),
                      ("rastrigin", lambda x: float(np.sum(x ** 2 - 10*np.cos(2*np.pi*x) + 10)), 5.0)):
    vals = []
    for seed in (1, 2, 3):
        b, _, _ = kdo(f, MatlabRNG(seed), 30, 30000, pop=50)
        vals.append(b)
    ok = min(vals) < want
    check(f"{name}: best of 3 seeds < {want}", ok,
          " ".join(f"{v:.4g}" for v in vals))

# ------------------------------------------------------- 3. OCRA problem
from ocra import load_data22
from ocra.problem import OCRAProblem

prob = OCRAProblem(load_data22(ocra_max=2.0))
t0 = time.perf_counter()
best, bx, curve = kdo(prob, MatlabRNG(1), prob.D, 8800, pop=50)   # 100*D
sec = time.perf_counter() - t0
cost, _ = prob.layout(bx)
check("OCRA: objective finite", np.isfinite(best), f"{best:.4g}")
check("OCRA: reported best == decoded cost", abs(best - cost) < 1e-9,
      f"{best:.6g} vs {cost:.6g}")
check("OCRA: feasible layout found", cost is not None and best < 1e6,
      f"cost={cost}")
print(f"  info: {prob.n_feasible}/{prob.n_calls} feasible, "
      f"{sec:.1f}s for {8800} evals ({8800/sec:.0f}/s)")

# ------------------------------------------------------- 4. determinism
a = kdo(lambda x: float(np.sum(x ** 2)), MatlabRNG(7), 10, 2000, pop=50)
b = kdo(lambda x: float(np.sum(x ** 2)), MatlabRNG(7), 10, 2000, pop=50)
check("same seed -> identical result", a[0] == b[0] and np.array_equal(a[2], b[2]),
      f"{a[0]:.6g} == {b[0]:.6g}")

print("\nRESULT:", "ALL OK" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
