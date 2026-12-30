"""Smoke test: every arm of the league runs end-to-end on a tiny budget.

Catches signature mismatches, NaN/inf leaking out of the objective, and
non-finite curves -- before any real experiment is launched.
"""
import sys, time
import numpy as np
sys.path.insert(0, r"D:\ST\Mahmood Kazemi\ocra_league")

from ocra import load_data22
from ocra.problem import OCRAProblem
from league import ORDER, REGISTRY, call, rng_for, LEAGUE_OF

data = load_data22(ocra_max=2.0)
MAXFES = 600

print(f"{'algo':5s} {'league':6s} {'best':>8s} {'feas%':>6s} {'evals':>6s} "
      f"{'curve':>6s} {'sec':>6s}  status")
print("-" * 62)

all_ok = True
for name in ORDER:
    spec = REGISTRY[name]
    prob = OCRAProblem(data)
    rng = rng_for(12345 + ORDER.index(name))
    t = time.perf_counter()
    try:
        best, bx, curve = call(name, prob, rng, prob.D, MAXFES, spec["pop"])
        sec = time.perf_counter() - t
        finite = np.all(np.isfinite(curve))
        decoded = None
        if bx is not None:
            cost, _ = prob.layout(bx)
            decoded = cost
        # the reported best must be the *decoded* feasible cost when the
        # run found anything feasible at all
        consistent = (decoded is None) or (abs(decoded - best) < 1e-9)
        ok = finite and consistent and np.isfinite(best)
        all_ok &= ok
        status = "ok" if ok else (f"curve_finite={finite} consistent={consistent}")
        print(f"{name:5s} {LEAGUE_OF[name]:<6d} {best:8.1f} "
              f"{100*prob.feasible_rate():5.0f}% {prob.n_calls:6d} "
              f"{len(curve):6d} {sec:6.2f}  {status}")
    except Exception as e:
        all_ok = False
        print(f"{name:5s} {LEAGUE_OF[name]:<6d} {'RAISED':>8s} "
              f"{'':>6s} {'':>6s} {'':>6s} {time.perf_counter()-t:6.2f}  "
              f"{type(e).__name__}: {e}")

print("-" * 62)
print("SMOKE:", "ALL ARMS OK" if all_ok else "FAILURES PRESENT")
sys.exit(0 if all_ok else 1)
