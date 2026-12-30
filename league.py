"""The twelve-arm league: registry, leagues and published parameters.

Two leagues of five plus two arms *outside* the league test, exactly as
proposal 3-3-1 and table 1 extended with KDO:

    League 1  PSO  GWO  WOA  HHO  ABC        population / metaphor-based
    League 2  SA   TS   VNS  DE   MA         single-solution / hybrid
    outside   GA   (baseline)   KDO  (proposed method, Moodi et al. 2026)

GA and KDO carry ``league = 0`` and are **excluded from the Kruskal-Wallis
league test** -- that test contrasts league 1 with league 2 only, so it
stays a balanced 5 vs 5 no matter how many challenger arms are reported.
Both are still ranked, Friedman-tested and given A12 values alongside the
two leagues.

The split criterion is fixed *before* any experiment is run (proposal
3-3-1): an algorithm belongs to league 1 when its update rule is stated
in the language of its source metaphor, to league 2 when it is stated as
a mathematical or local-search rule.  DE sits in league 2 as a
math-based rule; SA is the acknowledged edge case the proposal itself
names (threats to validity) -- the Kruskal-Wallis league test is what
makes that choice auditable rather than arbitrary.  KDO is deliberately
*not* placed by that criterion: it is the method this study proposes, so
reporting it inside either league would both unbalance the test and make
the comparison self-serving.  It is reported as a separate challenger.

Parameters are the *published* defaults, never tuned per instance.
``pop = 50`` for every population method (proposal), ``MAXFES`` is set by
the driver, not here.
"""

import numpy as np

from eda_algorithms import pso, gwo, woa, hho, de, sa, ga
from new_algorithms import abc, ts, vns, ma
from kdo import kdo

POP = 50

LEAGUE1 = ("PSO", "GWO", "WOA", "HHO", "ABC")
LEAGUE2 = ("SA", "TS", "VNS", "DE", "MA")
OUTSIDE = ("GA", "KDO")          # baseline + proposed, not in the league test
LEAGUE_OF = {name: 1 for name in LEAGUE1}
LEAGUE_OF.update({name: 2 for name in LEAGUE2})
LEAGUE_OF.update({name: 0 for name in OUTSIDE})

REGISTRY = {
    "PSO": dict(fn=pso, params=r"$w=0.7298$, $c_1=c_2=1.49618$; pop = 50",
                pop=POP, single=False),
    "GWO": dict(fn=gwo, params=r"$a: 2\rightarrow 0$; pop = 50",
                pop=POP, single=False),
    "WOA": dict(fn=woa, params=r"$a: 2\rightarrow 0$, $b=1$; pop = 50",
                pop=POP, single=False),
    "HHO": dict(fn=hho, params=r"$E_0\in[-1,1]$; pop = 50",
                pop=POP, single=False),
    "ABC": dict(fn=abc, params=r"$SN = 25$, $limit = SN$; pop = 50",
                pop=POP, single=False),
    "SA":  dict(fn=sa,  params=r"$T_0 = 1\rightarrow 10^{-4}$ geometric; single solution",
                pop=None, single=True),
    "TS":  dict(fn=ts,  params=r"tenure $= \lfloor D/10\rfloor$, 10 candidates/iter; single solution",
                pop=None, single=True),
    "VNS": dict(fn=vns, params=r"$k_{max}=4$, first-improvement descent; single solution",
                pop=None, single=True),
    "DE":  dict(fn=de,  params=r"DE/rand/1/bin, $F=0.5$, $CR=0.9$; pop = 50",
                pop=POP, single=False),
    "MA":  dict(fn=ma,  params=r"GA skeleton + descent on elite, $budget = 25$; pop = 50",
                pop=POP, single=False),
    "GA":  dict(fn=ga,  params=r"tournament 3, SBX $\eta=20$ ($p_c=0.9$), poly. mut. $\eta=20$; pop = 50",
                pop=POP, single=False),
    "KDO": dict(fn=kdo, params=r"$MemorySize=25$, $H=5$, $M_{KR}=0.7$, $M_{TP}=0.5$, "
                               r"$NL: 100\rightarrow10$; pop = 50",
                pop=POP, single=False),
}

ORDER = list(LEAGUE1) + list(LEAGUE2) + list(OUTSIDE)
assert set(ORDER) == set(REGISTRY), "registry / league mismatch"


def call(name, fn, rng, D, max_fes, pop=None):
    """Uniform dispatch: single-solution arms are called without ``pop``."""
    spec = REGISTRY[name]
    if spec["single"]:
        return spec["fn"](fn, rng, D, max_fes, None)
    return spec["fn"](fn, rng, D, max_fes, pop if pop is not None else spec["pop"])


from matlab_rng import MatlabRNG, rng_for   # noqa: E402  (re-exported)
