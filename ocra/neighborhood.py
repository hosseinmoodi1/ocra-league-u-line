"""The shared move set used by every neighbourhood-based algorithm.

Rationale (voice note 2 / proposal 3-3-1)
----------------------------------------
All twelve arms search the *same* representation -- the random-key
vector ``u in [0,1]^D`` with ``D = n*m`` -- decoded by the very same
``ga_decoder`` and scored by the very same objective.  For the algorithms
whose mechanism *is* a walk over a neighbourhood (TS, VNS, MA) the
neighbourhood itself is therefore also shared: otherwise a ranking
difference could be caused by the moves rather than by the acceptance /
walking strategy, which is exactly the confound the reviewer flagged as
open issue 5.1 in the companion paper.  SA is the documented exception:
its published move is a classic isotropic Gaussian step on all coordinates
(``eda_algorithms.sa``), kept as published rather than replaced by the
shared moves.

Four moves of increasing scope
------------------------------
====================  =====================================================
``N1`` point jitter   one coordinate ``x_j += N(0, 0.05)`` (small step)
``N2`` point reset    one coordinate ``x_j ~ U(0,1)``     (full-range jump)
``N3`` block jitter   ``ceil(0.1 D)`` consecutive coordinates, ``N(0, 0.1)``
``N4`` multi-swap     ``ceil(0.05 D)`` random pair swaps of coordinates
====================  =====================================================

A move is returned as ``(key, move, y)``:

``key``
    hashable descriptor used as a *tabu attribute* (kind + coordinates,
    never the random draw), so TS can store it in a set.
``move``
    fully specified operator ``(kind, indices, parameters)`` -- applying it
    twice yields the same point, which makes moves reproducible.
``y = move(x)``
    the neighbouring point, always inside ``[0,1]^D``.
"""

import numpy as np

MOVE_NAMES = ("N1 point jitter", "N2 point reset", "N3 block jitter", "N4 multi-swap")

# scope parameters
N3_FRAC = 0.10     # block length as a fraction of D
N4_FRAC = 0.05     # number of swaps as a fraction of D
SIGMA1 = 0.05      # N1 step size
SIGMA3 = 0.10      # N3 step size


def _block_len(D):
    return max(1, int(np.ceil(N3_FRAC * D)))


def _n_swaps(D):
    return max(1, int(np.ceil(N4_FRAC * D)))


def apply_move(x, move):
    """Apply a fully specified move; never leaves ``[0,1]^D``."""
    kind, idx, par = move
    y = np.asarray(x, dtype=float).copy()
    if kind == 0:                                   # N1
        j = idx[0]
        y[j] = y[j] + par[0]
    elif kind == 1:                                 # N2
        y[idx[0]] = par[0]
    elif kind == 2:                                 # N3
        j, L = idx
        y[j:j + L] = y[j:j + L] + np.asarray(par, dtype=float)
    else:                                           # N4
        for a, b in par:
            y[a], y[b] = y[b], y[a]
    return np.clip(y, 0.0, 1.0)


def sample_move(x, rng, k=None):
    """Draw one move of type ``k`` (0..3); ``k=None`` picks uniformly.

    Returns ``(tabu_key, move, y)``.
    """
    x = np.asarray(x, dtype=float)
    D = x.size
    if k is None:
        k = int(rng.integers(4))
    k = int(k) % 4

    if k == 0:                                              # N1
        j = int(rng.integers(D))
        g = float(rng.normal(0.0, SIGMA1))
        move = (0, (j,), (g,))
        key = (0, j)
    elif k == 1:                                            # N2
        j = int(rng.integers(D))
        v = float(rng.random())
        move = (1, (j,), (v,))
        key = (1, j)
    elif k == 2:                                            # N3
        L = _block_len(D)
        j = int(rng.integers(max(1, D - L + 1)))
        g = rng.normal(0.0, SIGMA3, L)
        move = (2, (j, L), tuple(float(v) for v in g))
        key = (2, j, L)
    else:                                                   # N4
        S = _n_swaps(D)
        Dm = max(2, D)
        pairs = []
        for _ in range(S):
            a = int(rng.integers(Dm))
            b = (a + 1 + int(rng.integers(Dm - 1))) % Dm     # b != a
            pairs.append((a, b))
        move = (3, (), tuple(pairs))
        key = (3, tuple(sorted(pairs)))
    return key, move, apply_move(x, move)


def local_descent(x, f, ev, rng, budget=None):
    """First-improvement descent over the shared 4-move set.

    ``ev`` is an EDA-style evaluation counter (``ev.n``, ``ev.max_fes``).
    ``budget`` caps the number of evaluations spent here (``None`` = only
    the global budget applies).  Returns ``(x, f)``.
    """
    used = 0
    improved = True
    while improved and (budget is None or used < budget) and ev.n < ev.max_fes:
        improved = False
        for kind in range(4):
            if (budget is not None and used >= budget) or ev.n >= ev.max_fes:
                break
            _, _, y = sample_move(x, rng, k=kind)
            fy = ev(y)
            used += 1
            if fy < f:                     # strict: costs tie often, no cycling
                x, f, improved = y, fy, True
                break                      # restart the scan (first-improvement)
    return x, f
