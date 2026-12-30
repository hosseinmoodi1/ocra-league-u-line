"""Adapter: OCRA instance  ->  the ``fn : [0,1]^D -> R`` contract.

Search space
------------
Every algorithm sees one flat random-key vector ``u in [0,1]^D`` with
``D = n*m``, reshaped **row-major** (C order)::

    u[i*m + j]  <->  chrom[i, j]      (key of task i in model j)

``ga_decoder`` maps ``chrom`` to a line layout; nothing else in the
pipeline is algorithm-specific.  One adapter, twelve arms.

Constraint handling -- the penalty contract
-------------------------------------------
``ga_decoder`` returns ``ok = False`` (and often ``cost = inf``) for an
infeasible layout, which would poison PSO/GWO/WOA velocity arithmetic with
``inf``/``NaN``.  The objective is therefore wrapped as a *scalar*
realisation of Deb's feasibility-first rules (reviewer issue 5.2 of the
companion paper):

======  ==========================================================
rule 1  feasible always beats infeasible      -> ``BIG`` > any cost
rule 2  among infeasible, smaller violation wins
rule 3  among feasible, smaller cost wins
======  ==========================================================

with ``BIG = 1e6`` (the published optimum is 226, the worst feasible
layout is below 2000), so the scalar order *is* Deb's lexicographic order.
Structural failures -- the decoder could not even finish the constructive
phase -- are flattened at ``2*BIG``: they carry no usable gradient and are
strictly worse than any completed layout.
"""

import numpy as np

from .core import prepare_line, ga_decoder

BIG = 1e6


def penalty(s, ok, d, big=BIG):
    """Scalar objective for one decoded layout (Deb feasibility-first)."""
    if ok:
        return float(s["cost"])
    if "time_used" in s:
        # construction finished; grade the violation so the search can climb
        excess = s["excess"]
        v = float(np.maximum(excess, 0.0).max()) if excess.size else 0.0
        v += float(np.maximum(s["time_used"] - d["c"][None, :], 0.0).sum())
        return big + v
    return 2.0 * big                     # aborted during construction


class OCRAProblem:
    """Prepared instance + objective.  ``D``, ``decode`` and ``fn`` on it."""

    def __init__(self, data, big=BIG):
        self.d = prepare_line(data)
        self.n, self.m = self.d["t"].shape
        self.D = self.n * self.m
        self.big = float(big)
        self.n_feasible = 0
        self.n_calls = 0

    def decode(self, u):
        u = np.asarray(u, dtype=float).reshape(self.n, self.m)
        return ga_decoder(u, self.d)

    def __call__(self, u):
        s, ok = self.decode(u)
        self.n_calls += 1
        self.n_feasible += bool(ok)
        return penalty(s, ok, self.d, self.big)

    # -- analysis helpers ------------------------------------------------
    def feasible_rate(self):
        return self.n_feasible / max(1, self.n_calls)

    def layout(self, u):
        """Decode ``u`` and return ``(cost, positions)`` or ``(None, None)``."""
        s, ok = self.decode(u)
        return (float(s["cost"]), s["station_model"]) if ok else (None, None)


def make_objective(data, big=BIG):
    """Return ``(problem, fn)`` -- the pair every algorithm is handed."""
    p = OCRAProblem(data, big=big)
    return p, p
