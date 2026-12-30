"""Baseline random-key GA -- port of main_GA.m, ga_crossover.m, ga_mutate.m.

Kept byte-for-byte equivalent in *structure* (elite preservation, tournament
selection, complementary uniform crossover, uniform mutation) so that it can
serve as the reference arm of the league.  The RNG is numpy's MT19937, which
matches MATLAB's ``rng(seed,'twister')`` stream; matrix fills are done in
MATLAB's column-major order.
"""

import time
import numpy as np


def _fill(rng, shape):
    """rand(shape) in MATLAB's column-major order."""
    return rng.random(int(np.prod(shape))).reshape(shape, order="F")


def select_parent(pool, cost, k, rng):
    c = pool[rng.permutation(pool.size)[: min(k, pool.size)]]
    return int(c[np.argmin(cost[c])])


def ga_crossover(a, b, rng, complement=True):
    mask = _fill(rng, a.shape) > 0.5
    x, y = a.copy(), b.copy()
    x[mask] = b[mask]
    if not complement:
        mask = ~mask
    y[mask] = a[mask]
    return x, y


def ga_mutate(chrom, mu, rng):
    mask = _fill(rng, chrom.shape) < mu
    chrom = chrom.copy()
    if mask.any():
        chrom[mask] = rng.random(int(mask.sum()))
    return chrom


def run_ga(data, pop_size=50, n_gen=200, seed=1, elite_n=4, tour_size=4,
           complement=None, verbose=False):
    from .core import prepare_line, ga_decoder

    n, m = data["t"].shape
    mu = 6.0 / (n * m)
    if complement is None:
        complement = data.get("complement", True)
    assert pop_size > elite_n and n_gen >= 0 and float(n_gen).is_integer()
    d = prepare_line(data)

    # MATLAB ``rng(seed,'twister')`` is the legacy MT19937 with the same
    # seeding as numpy's *legacy* RandomState -- ``RandomState(1).rand()``
    # == ``0.417022004702574`` == the first ``rng(1,'twister')`` draw.
    # ``default_rng`` (PCG64) does NOT match.  MatlabRNG wraps that stream
    # behind the Generator API used by the rest of the code base.
    from matlab_rng import MatlabRNG
    rng = MatlabRNG(seed)
    pop = _fill(rng, (pop_size, n, m))
    cost = np.full(pop_size, np.inf)
    first = 0
    best = {"cost": np.inf, "history": np.full(n_gen + 1, np.inf)}
    t0 = time.perf_counter()

    for gen in range(n_gen + 1):
        for h in range(first, pop_size):
            s, ok = ga_decoder(pop[h], d)
            cost[h] = np.inf
            if ok and np.isfinite(s["cost"]):
                cost[h] = s["cost"]
                if s["cost"] < best["cost"]:
                    best.update(cost=s["cost"], solution=s, chrom=pop[h].copy(),
                                gen_to_best=gen,
                                time_to_best=time.perf_counter() - t0)
        pool = np.flatnonzero(np.isfinite(cost))
        best["history"][gen] = best["cost"]
        if verbose:
            print(f"Gen {gen} | feasible {pool.size}/{pop_size} | best {best['cost']}")
        if gen == n_gen:
            break
        if pool.size == 0:
            pop = _fill(rng, (pop_size, n, m))
            first = 0
            continue
        order = np.argsort(cost, kind="stable")
        e = min(elite_n, pool.size)
        nxt = np.zeros_like(pop)
        nxt[:e] = pop[order[:e]]
        h = e
        while h < pop_size:
            a = select_parent(pool, cost, tour_size, rng)
            b = select_parent(pool, cost, tour_size, rng)
            x, y = ga_crossover(pop[a], pop[b], rng, complement)
            nxt[h] = ga_mutate(x, mu, rng)
            if h + 1 < pop_size:
                nxt[h + 1] = ga_mutate(y, mu, rng)
            h += 2
        pop = nxt
        cost[:e] = cost[order[:e]]
        first = e

    if not np.isfinite(best["cost"]):
        raise RuntimeError("line:NoFeasible -- no feasible individual found.")
    best["seconds"] = time.perf_counter() - t0
    return best
