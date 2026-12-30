"""Instance data for the 22-task / 4-model mixed-model U-line.

Direct transcription of Dr.MoodiFiles\\New22Tasks\\Data.m.
Synthetic bilateral OCRA inputs -- NOT measurements.
"""

import numpy as np


def _mround(x):
    """MATLAB round(): half away from zero (numpy rounds half to even)."""
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def load_data22(ocra_max=2.0, repair_limit=3, joint=True, complement=True, tol=1e-6):
    """Return the raw instance dict, exactly as Data.m builds it."""
    n, m = 22, 4
    d = {}
    d["nTasks"] = n
    d["nModels"] = m
    d["t"] = np.array([
        [4, 4, 4, 4], [11, 11, 11, 11], [1, 1, 1, 1], [0, 0, 11, 11],
        [6, 6, 6, 6], [10, 10, 10, 10], [7, 0, 0, 7], [11, 11, 11, 11],
        [6, 6, 6, 0], [3, 3, 3, 0], [8, 8, 8, 0], [2, 2, 0, 2],
        [7, 0, 7, 7], [8, 8, 0, 8], [0, 4, 0, 4], [0, 0, 5, 5],
        [9, 9, 9, 9], [0, 12, 12, 12], [0, 7, 7, 7], [11, 0, 11, 11],
        [5, 5, 5, 5], [2, 2, 2, 2]], dtype=float)
    d["q"] = np.array([0.3, 0.3, 0.2, 0.2])
    d["c"] = np.array([16.0, 16.0, 19.0, 19.0])
    d["SC"] = 10.0
    d["TC"] = np.array([11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1,
                        2, 3, 4, 5, 6, 7, 8, 9, 8, 7, 6], dtype=float)
    d["precList"] = np.array([
        [1, 3], [1, 4], [2, 4], [2, 5], [3, 5], [3, 6], [4, 6], [5, 7],
        [6, 8], [7, 9], [8, 9], [8, 10], [9, 12], [10, 11], [11, 13],
        [12, 13], [13, 14], [14, 17], [14, 18], [15, 17], [16, 18],
        [17, 20], [17, 21], [18, 19], [19, 22], [20, 22], [21, 22]],
        dtype=np.int64)

    d["joint"] = bool(joint)
    d["complement"] = bool(complement)
    d["repairLimit"] = int(repair_limit)
    d["OCRA_max"] = float(ocra_max)
    d["tol"] = float(tol)
    d["nLimbs"] = 2
    d["limbs"] = ["R", "L"]
    d["nStationsMax"] = n

    assert d["t"].shape == (n, m) and np.all(np.isfinite(d["t"])) and np.all(d["t"] >= 0)
    assert d["q"].size == m and np.all(d["q"] >= 0) and abs(d["q"].sum() - 1.0) <= d["tol"]
    assert np.all(np.isfinite(d["c"])) and np.all(d["c"] > 0) and np.all(d["t"].max(axis=0) <= d["c"])
    assert np.isfinite(d["OCRA_max"]) and d["OCRA_max"] > 0

    d["exist"] = d["t"] > 0

    # ---- synthetic exposure profiles: (task, model, limb); 0=R, 1=L
    I, J = np.meshgrid(np.arange(1, n + 1), np.arange(1, m + 1), indexing="ij")
    dd = np.repeat(d["t"][:, :, None], 2, axis=2)          # minutes, both limbs active
    rate = np.zeros_like(dd)                               # technical actions per minute
    rate[:, :, 0] = 24 + 3 * np.mod(I + J, 4)
    rate[:, :, 1] = 18 + 3 * np.mod(2 * I + J, 4)
    Ff = np.ones_like(dd)
    Fp = np.ones_like(dd)
    Fa = np.ones_like(dd)
    d["Fr"] = 0.90 * np.ones(d["nStationsMax"])
    Ff[2::3, :, 1] = 0.85        # data.Ff(3:3:end,:,2)
    Fp[3::4, :, 0] = 0.70        # data.Fp(4:4:end,:,1)
    rate[1, :, 0] = 38.0         # deliberately demanding task t2, right limb
    Ff[1, :, 0] = 0.50
    Fp[1, :, 0] = 0.70

    # ---- unweighted action counts; q and station recovery applied at aggregation
    active = dd > 0
    a = np.zeros_like(dd)
    a[active] = np.maximum(1.0, _mround(rate[active] * dd[active]))
    b = 30.0 * Ff * Fp * Fa * dd
    assert np.all(a[~active] == 0) and np.all(b[~active] == 0)
    assert np.all(np.isfinite(a[active])) and np.all(a[active] > 0)
    assert np.all(np.isfinite(b[active])) and np.all(b[active] > 0)
    d["a"], d["b"] = a, b
    d["d_minutes"] = dd
    return d
