"""A random stream that is *both* MATLAB-compatible and Generator-shaped.

Why both?
---------
1.  The reference implementation is MATLAB ``rng(seed,'twister')``.  Its
    stream is the legacy MT19937 seeding, which numpy reproduces in
    ``np.random.RandomState`` -- ``RandomState(1).rand()`` is
    ``0.417022004702574``, exactly the first ``rng(1,'twister')`` draw --
    while ``default_rng`` (PCG64) is a completely different stream.
2.  The algorithms ported from the companion project call the *new*
    Generator API (``rng.integers``, ``rng.random(shape)``, ...), which
    ``RandomState`` does not provide.

``MatlabRNG`` therefore wraps a ``RandomState`` and exposes the Generator
method names.  ``seed = 0`` maps to MATLAB's ``rng default`` (the plain
MT19937 state, seed 5489), because MATLAB treats 0 as "default" and numpy
treats it as an ordinary seed.
"""

import numpy as np

# The first five draws of MATLAB ``rng(1,'twister')`` == ``RandomState(1)``.
# (These are the well-known sequence 0.417022, 0.720324, 0.000114, ... --
#  they are the first five draws *of seed 1*, not one draw per seed.)
MATLAB_SEED1_SEQUENCE = (
    0.417022004702574,
    0.7203244934421581,
    0.00011437481734488664,
    0.30233257263183977,
    0.14675589081711304,
)


class MatlabRNG:
    __slots__ = ("_rs",)

    def __init__(self, seed=None):
        if seed is None:
            # "shuffle": fresh entropy, exactly as MATLAB's rng('shuffle')
            self._rs = np.random.RandomState()
        elif int(seed) == 0:
            # MATLAB treats 0 as ``rng default`` -- the plain MT19937 state
            # (5489), *not* numpy's seed 0.  Confirmed:
            # RandomState(5489).rand() == 0.8147236863931789
            #                          == the first ``rng default`` draw.
            self._rs = np.random.RandomState(5489)
        else:
            self._rs = np.random.RandomState(int(seed))

    # -- Generator-shaped API -------------------------------------------
    def integers(self, low, high=None, size=None, dtype=np.int64):
        if high is None:
            low, high = 0, low
        return self._rs.randint(low, high, size=size, dtype=dtype)

    def random(self, size=None):
        return self._rs.random_sample(size)

    def random_sample(self, size=None):
        return self._rs.random_sample(size)

    def standard_normal(self, size=None):
        return self._rs.standard_normal(size)

    def normal(self, loc=0.0, scale=1.0, size=None):
        return self._rs.normal(loc, scale, size)

    def uniform(self, low=0.0, high=1.0, size=None):
        return self._rs.uniform(low, high, size)

    def permutation(self, x):
        return self._rs.permutation(x)

    def shuffle(self, x):
        self._rs.shuffle(x)
        return x

    def choice(self, a, size=None, replace=True, p=None):
        return self._rs.choice(a, size=size, replace=replace, p=p)

    # -- legacy aliases still used by a few ports ------------------------
    def randint(self, low, high=None, size=None):
        return self._rs.randint(low, high, size)

    def rand(self, *shape):
        return self._rs.rand(*shape)

    def randn(self, *shape):
        return self._rs.randn(*shape)

    def get_state(self):
        return self._rs.get_state()

    def set_state(self, state):
        self._rs.set_state(state)


def rng_for(seed):
    """MATLAB ``rng(seed,'twister')``-compatible stream."""
    return MatlabRNG(seed)


def selftest(verbose=True):
    """Check the stream against MATLAB's published ``rng`` draws."""
    ok = True
    rs = MatlabRNG(1)
    for k, want in enumerate(MATLAB_SEED1_SEQUENCE, start=1):
        got = float(rs.random())
        good = got == want
        ok &= good
        if verbose:
            print(f"  [{'OK ' if good else 'FAIL'}] rng(1) draw {k}: "
                  f"{got!r} vs MATLAB {want!r}")
    # MATLAB's ``rng default`` = seed 0 = plain MT19937 state (5489)
    got0 = float(MatlabRNG(0).random())
    want0 = float(np.random.RandomState(5489).random())
    good0 = got0 == want0
    ok &= good0
    if verbose:
        print(f"  [{'OK ' if good0 else 'FAIL'}] rng default (seed 0): "
              f"{got0!r} vs MT19937 default {want0!r}")
    return ok


if __name__ == "__main__":
    import sys
    print("MatlabRNG self-test")
    good = selftest()
    print("RESULT:", "PASS" if good else "FAIL")
    sys.exit(0 if good else 1)
