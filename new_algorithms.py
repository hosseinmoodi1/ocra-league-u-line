"""The four metaheuristics missing from the companion EDA code base.

Contract (identical to ``eda_algorithms.py``)::

    best, best_x, curve = algo(fn, rng, D, max_fes, pop)

    fn     : [0,1]^D -> R     finite everywhere (penalty-wrapped objective)
    rng    : numpy RandomState / Generator
    D      : n*m              dimension of the random-key vector
    max_fes: evaluation budget
    pop    : population size for population methods, None for single-solution

Proposal table 1 (to be confirmed with Dr. Kazemi):
    League 1  PSO  GWO  WOA  HHO  ABC          (population / metaphor-based)
    League 2  SA   TS   VNS  DE   MA           (single-solution / hybrid)
    baseline  GA

ABC  Karaboga 2005/2007, published defaults: SN = pop/2 food sources,
     limit = SN, onlooker count = SN, fitness 1/(1+f) (f >= 0 here).
TS   Glover 1986/1989, tenure = max(1, D//10), 10 candidates/iteration,
     aspiration when a tabu move beats the global best.
VNS  Mladenovic & Hansen 1997, shaking = shared move k, then
     first-improvement descent, k = 1..4.
MA   Moscato 1989: the reference GA + a bounded memetic descent step on
     the best individual of each generation.

TS, VNS and MA all draw their neighbours from
``ocra.neighborhood.sample_move`` -- the *same* four moves -- so a ranking
difference between them is attributable to the acceptance / walking
strategy and not to the neighbourhood (proposal 3-3-1; reviewer issue 5.1).
SA is the exception: its published move is an isotropic Gaussian step on
all coordinates (``eda_algorithms.sa``), not one of the shared moves.
"""

import numpy as np

from eda_algorithms import Counter, _init_pop, _sbx, _poly_mut
from ocra.neighborhood import sample_move, local_descent, MOVE_NAMES

__all__ = ["abc", "ts", "vns", "ma", "MOVE_NAMES"]


# --------------------------------------------------------------- helpers
def _other(i, n, rng):
    """A uniform index in [0,n) different from i."""
    j = int(rng.randint(n))
    while j == i:
        j = int(rng.randint(n))
    return j


def _mutate(rng, X, F, i, ev):
    """ABC's single-coordinate neighbour ``v_i = x_i + phi (x_i - x_k)``."""
    SN, D = X.shape
    k = _other(i, SN, rng)
    j = int(rng.randint(D))
    v = X[i].copy()
    v[j] = X[i, j] + rng.uniform(-1.0, 1.0) * (X[i, j] - X[k, j])
    np.clip(v, 0.0, 1.0, out=v)
    f = ev(v)
    if f < F[i]:
        X[i], F[i] = v, f
        return True
    return False


# ------------------------------------------------------------------- ABC
def abc(fn, rng, D, max_fes, pop=50):
    """Artificial Bee Colony (Karaboga 2005, Karaboga & Basturk 2007)."""
    ev = Counter(fn, max_fes)
    SN = max(2, pop // 2)
    X = _init_pop(rng, SN, D)
    F = np.array([ev(x) for x in X])
    trial = np.zeros(SN, dtype=int)
    limit = SN                                   # published default: limit = SN

    while ev.n < max_fes:
        # -- employed bees ------------------------------------------------
        for i in range(SN):
            if ev.n >= max_fes:
                break
            if _mutate(rng, X, F, i, ev):
                trial[i] = 0
            else:
                trial[i] += 1

        # -- onlooker bees (roulette on 1/(1+f); f >= 0 for this problem) --
        fit = 1.0 / (1.0 + np.maximum(F, 0.0))
        total = fit.sum()
        if not np.isfinite(total) or total <= 0:
            fit = np.full(SN, 1.0 / SN)
        else:
            fit = fit / total
        cum = np.cumsum(fit)
        for _ in range(SN):
            if ev.n >= max_fes:
                break
            i = int(np.searchsorted(cum, rng.random_sample(), side="right"))
            i = min(i, SN - 1)
            if _mutate(rng, X, F, i, ev):
                trial[i] = 0
            else:
                trial[i] += 1

        # -- scout bees ---------------------------------------------------
        for i in range(SN):
            if ev.n >= max_fes:
                break
            if trial[i] > limit:
                X[i] = rng.random_sample(D)
                F[i] = ev(X[i])
                trial[i] = 0

    return ev.finish()


# -------------------------------------------------------------------- TS
def ts(fn, rng, D, max_fes, pop=None, n_cand=10, tenure=None):
    """Tabu Search (Glover 1986, 1989) over the shared 4-move neighbourhood.

    The tabu attribute is the move *kind + coordinates* (never the random
    draw), stored with an expiry iteration.  Aspiration: a tabu move is
    taken anyway when it beats the global best.
    """
    ev = Counter(fn, max_fes)
    if tenure is None:
        tenure = max(1, D // 10)
    x = rng.random_sample(D)
    f = ev(x)
    best, bx = f, x.copy()
    tabu = {}
    it = 0

    while ev.n < max_fes:
        it += 1
        evaluated = []
        for _ in range(n_cand):
            if ev.n >= max_fes:
                break
            key, _, y = sample_move(x, rng)
            evaluated.append((key, y, ev(y)))
        if not evaluated:
            break

        free = [e for e in evaluated if tabu.get(e[0], -1) < it]
        if free:
            key, y, fy = min(free, key=lambda e: e[2])
        else:                                    # everything tabu: move anyway
            key, y, fy = min(evaluated, key=lambda e: e[2])
        if fy < best:                            # aspiration overrides tabu
            key, y, fy = min(evaluated, key=lambda e: e[2])

        x, f = y, fy
        tabu[key] = it + tenure
        if fy < best:
            best, bx = fy, y.copy()

    return ev.finish()


# ------------------------------------------------------------------- VNS
def vns(fn, rng, D, max_fes, pop=None, k_max=4, descent_budget=None):
    """Variable Neighbourhood Search (Mladenovic & Hansen 1997).

    Shake with shared move ``k`` (k = 1..4 => N1..N4), then run the shared
    first-improvement descent; accept on improvement and reset k, else
    widen the neighbourhood.
    """
    ev = Counter(fn, max_fes)
    x = rng.random_sample(D)
    f = ev(x)
    best, bx = f, x.copy()
    k = 1

    while ev.n < max_fes:
        _, _, y = sample_move(x, rng, k=k - 1)
        fy = ev(y)
        y, fy = local_descent(y, fy, ev, rng, budget=descent_budget)
        if fy < f:
            x, f = y, fy
            if fy < best:
                best, bx = fy, y.copy()
            k = 1
        else:
            k = k % k_max + 1
    return ev.finish()


# -------------------------------------------------------------------- MA
def ma(fn, rng, D, max_fes, pop=30, ls_budget=None):
    """Memetic Algorithm (Moscato 1989): reference GA + bounded local search.

    The GA part is the same SBX (eta 20, pc 0.9) / polynomial mutation
    (eta 20, pm = 1/D) / tournament-3 / elitism-2 skeleton used by the
    ``ga`` arm, so the added value of the memetic step is isolated.
    """
    ev = Counter(fn, max_fes)
    X = _init_pop(rng, pop, D)
    F = np.array([ev(x) for x in X])
    if ls_budget is None:
        ls_budget = max(4, pop // 2)

    while ev.n < max_fes:
        Xn = X.copy()
        o = np.argsort(F)
        Xn[:2] = X[o[:2]]                        # elitism: keep best 2
        for i in range(2, pop):
            if ev.n >= max_fes:
                break
            def tourney():
                cand = rng.choice(pop, 3, replace=False)
                return X[cand[int(np.argmin(F[cand]))]]
            pa, pb = tourney(), tourney()
            if rng.random_sample() < 0.9:
                c1, c2 = _sbx(rng, pa, pb)
            else:
                c1, c2 = pa, pb
            Xn[i] = _poly_mut(rng, c1 if rng.random_sample() < 0.5 else c2)
        Fn = F.copy()
        for i in range(2, pop):
            if ev.n >= max_fes:
                break
            Fn[i] = ev(Xn[i])

        if ev.n < ev.max_fes:                    # memetic step
            b = int(np.argmin(Fn))
            y, fy = local_descent(Xn[b], Fn[b], ev, rng, budget=ls_budget)
            Xn[b], Fn[b] = y, fy

        X, F = Xn, Fn
        if ev.n >= max_fes:
            break
    return ev.finish()
