"""KDO -- Karma-Dharma Optimizer (Moodi et al., Sci. Rep. 16, 35014, 2026).

Faithful port of the reference implementation ``Prime_Version/2017/KDO.m``
from https://github.com/hosseinmoodi1/KDO-Optimizer (Zenodo 10.5281/zenodo.21327965).
Nothing is re-tuned: ``MemorySize = 25``, ``H = 5``,
``M_KR = 0.7``, ``M_TP = 0.5``, ``NL: 100 -> 10``, all as published.

Three operators, mapped 1:1 from the MATLAB source:

* **Karma** (exploitation) -- ``rand < KR_i``:
  ``alpha = (f_i - f_best)/(f_worst - f_best)`` (0.5 when flat),
  ``step = [alpha (Pbest_i - X_i) + beta (X_best - X_i)] * N(0,1)``.
* **Dharma** (memory-guided exploration) -- otherwise: gain-weighted average
  of two random Cosmic-Memory records, ``V = X_best + gamma * T`` with
  ``gamma ~ U(0.5, 1)``; falls back to ``N(0,1)^D`` when fewer than two
  records exist.
* **Nirvana Reset** -- agent reinitialised once its stall counter reaches
  ``NL(t) = round(100 - 90 * t/T_max)``, which tightens over the run.

Both phases are followed by the same binomial crossover (Karmic Inheritance)
with the adaptive ``TP_i``, then greedy selection.  On success the
displacement-gain pair is archived and ``(KR_i, TP_i)`` are pushed into the
circular historical memory that regenerates the next iteration's parameters.

The search box is the shared ``[0,1]^D``; the ``Counter`` clips and counts,
so the budget is spent exactly as for every other arm of the league.
"""
import numpy as np

from eda_algorithms import Counter

MEMORY_SIZE = 25      # Cosmic Memory capacity
H = 5                 # historical memory size for KR / TP
NL_MAX, NL_MIN = 100, 10
EPS = np.finfo(float).eps


def kdo(fn, rng, D, max_fes, pop=50):
    ev = Counter(fn, max_fes)

    # --- adaptive parameter memory (Eq. 2) -----------------------------
    M_KR = np.full(H, 0.7)
    M_TP = np.full(H, 0.5)
    k_mem = 0

    # --- population, personal/global bests -----------------------------
    X = rng.random((pop, D))
    Fit = np.array([ev(x) for x in X])
    if ev.n >= max_fes:
        return ev.finish()

    Stall = np.zeros(pop, dtype=int)
    Pbest, PbestVal = X.copy(), Fit.copy()
    b = int(np.argmin(Fit))
    BestScore, BestPos = float(Fit[b]), X[b].copy()

    # --- Cosmic Memory (displacement-gain pairs, Eq. 10) --------------
    M_Delta = np.zeros((MEMORY_SIZE, D))
    M_Gain = np.zeros(MEMORY_SIZE)
    m_count = 0

    S_KR = np.zeros(pop)
    S_TP = np.zeros(pop)

    it_max = max(1, (max_fes - pop) // pop)
    for t in range(1, it_max + 1):
        if ev.n >= max_fes:
            break

        # dynamic Nirvana Limit (Eq. 11)
        NL = int(round(NL_MAX - (NL_MAX - NL_MIN) * (t / it_max)))

        # adaptive parameter generation (Eqs. 3-4), one draw per agent
        idx = rng.integers(0, H, size=pop)
        KR = np.clip(M_KR[idx] + 0.1 * rng.standard_normal(pop), 0.0, 1.0)
        TP = np.clip(M_TP[idx] + 0.1 * rng.standard_normal(pop), 0.0, 1.0)

        f_best, f_worst = float(Fit.min()), float(Fit.max())
        sc = 0

        for i in range(pop):
            if ev.n >= max_fes:
                break

            if rng.random() < KR[i]:
                # ---------------- KARMA phase (Eqs. 5-6) ---------------
                alpha = 0.5 if f_worst == f_best else \
                    (Fit[i] - f_best) / (f_worst - f_best)
                beta = 1.0 - alpha
                step = (alpha * (Pbest[i] - X[i]) +
                        beta * (BestPos - X[i])) * rng.standard_normal(D)
                prop = X[i] + step
            else:
                # ---------------- DHARMA phase (Eq. 8) -----------------
                if m_count >= 2:
                    i1 = int(rng.integers(0, m_count))
                    i2 = int(rng.integers(0, m_count))
                    w1, w2 = M_Gain[i1], M_Gain[i2]
                    tr = (w1 * M_Delta[i1] + w2 * M_Delta[i2]) / (w1 + w2 + EPS)
                else:
                    tr = rng.standard_normal(D)
                gamma = 0.5 + rng.random() / 2.0
                prop = BestPos + gamma * tr

            # ------- Karmic Inheritance, binomial crossover (Eq. 7) ----
            j_rand = int(rng.integers(0, D))
            mask = rng.random(D) < TP[i]
            mask[j_rand] = True
            cand = X[i].copy()
            cand[mask] = prop[mask]
            cand = np.clip(cand, 0.0, 1.0)     # single-line bound control

            f = ev(cand)

            # ---------------- greedy selection (Eq. 9) ------------------
            if f < Fit[i]:
                gain = abs(Fit[i] - f)
                delta = cand - X[i]
                X[i], Fit[i] = cand, f
                Stall[i] = 0

                sc += 1
                S_KR[sc - 1], S_TP[sc - 1] = KR[i], TP[i]

                # cosmic memory: append, else O(1) random replacement
                if m_count < MEMORY_SIZE:
                    m_count += 1
                    j = m_count - 1
                else:
                    j = int(rng.integers(0, MEMORY_SIZE))
                M_Delta[j], M_Gain[j] = delta, gain

                if f < PbestVal[i]:
                    Pbest[i], PbestVal[i] = cand, f
                if f < BestScore:
                    BestScore, BestPos = float(f), cand.copy()
            else:
                Stall[i] += 1

            # ---------------- Nirvana Reset (Eq. 12) --------------------
            if Stall[i] >= NL:
                X[i] = rng.random(D)
                if ev.n < max_fes:              # rebirth costs one FEs
                    Fit[i] = ev(X[i])
                    Pbest[i], PbestVal[i] = X[i].copy(), Fit[i]
                    Stall[i] = 0
                    if Fit[i] < BestScore:
                        BestScore, BestPos = float(Fit[i]), X[i].copy()

        # --------- historical memory update (Eq. 13) -------------------
        if sc:
            M_KR[k_mem] = S_KR[:sc].mean()
            M_TP[k_mem] = S_TP[:sc].mean()
            k_mem = (k_mem + 1) % H

    return ev.finish()
