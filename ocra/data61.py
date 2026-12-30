"""Instance data for the 61-task / 4-model mixed-model U-line.

Direct transcription of Dr.MoodiFiles\\New61Tasks\\Data.m.
Synthetic bilateral OCRA inputs -- NOT measurements.
"""

import numpy as np


def load_data61(ocra_max=2.0, repair_limit=3, joint=True, complement=True, tol=1e-6):
    """Return the raw instance dict, exactly as Data.m builds it."""
    n, m = 61, 4
    d = {}
    d["nTasks"] = n
    d["nModels"] = m
    d["timeScale"] = 10          # exact capacity units per minute
    d["t"] = np.array([
        [1.2, 0.5, 1.6, 1.6], [2.5, 0, 3, 0], [0, 2.6, 1.6, 1.6],
        [0.7, 0, 0, 2], [1.4, 1.9, 3.4, 2.4], [1.8, 0.9, 0, 0],
        [0, 0.7, 2.7, 1.7], [0, 1.5, 0.5, 2.5], [1.5, 0, 0.6, 0.6],
        [1.5, 0.9, 0, 1.8], [0, 1.1, 2.9, 2.9], [1.1, 0, 3, 3],
        [2.5, 1.7, 0.6, 1.7], [0.9, 0, 1.5, 1.5], [1, 2.5, 0.7, 2.5],
        [2.6, 1.5, 1.3, 2.6], [1.8, 0.5, 0, 0.5], [1.8, 0.5, 0, 0.5],
        [1.1, 1.2, 1.2, 1.2], [1.4, 2.4, 3.3, 2.3], [0, 0.4, 0.6, 1.6],
        [2.2, 3.1, 0.9, 2.9], [3.3, 2.3, 3, 2], [2.3, 3.2, 3, 2],
        [2.5, 0, 2.7, 2.7], [3.2, 0.8, 0.8, 0], [1.4, 1, 2, 2],
        [0, 1.3, 2.3, 2.3], [1.8, 0, 1.9, 0], [3, 1.2, 1.4, 1.4],
        [1.2, 2.3, 2.8, 2.8], [2.1, 1.3, 1.1, 2.1], [0, 2, 0.8, 2.8],
        [1.2, 0, 2.2, 1.2], [0.8, 0, 2.5, 0.8], [1.2, 0, 2, 0],
        [0, 1.8, 1.6, 1.6], [1.3, 3.1, 1.4, 1.3], [2.5, 1.6, 3.3, 3.3],
        [2.5, 1.8, 1.2, 1.2], [0.8, 0.6, 1.8, 0], [0.4, 1.6, 1.2, 1.2],
        [1.4, 0.8, 3.2, 3.2], [0.4, 2, 0, 0], [0, 2.6, 0.7, 2.7],
        [2.6, 0, 1.8, 2.6], [0.7, 2.1, 1.2, 0.4], [1.1, 0.9, 3.2, 3.2],
        [0, 0.8, 0, 0], [0.7, 0.5, 1.5, 1.5], [2.1, 2.9, 0.3, 0.3],
        [0, 0, 0.9, 0.9], [1.5, 0, 3.1, 3.1], [0.5, 0.9, 0.7, 0.7],
        [1.6, 1.5, 0, 0], [2.6, 0, 1.8, 1.8], [0.8, 2.1, 2.9, 1.9],
        [2.2, 0.7, 0, 3], [1.5, 1.3, 3.2, 3.2], [3.3, 2.9, 0.9, 1.9],
        [0, 2.6, 0.7, 2.7]], dtype=float)
    d["q"] = np.array([0.25, 0.25, 0.25, 0.25])
    d["c"] = np.array([10.0, 9.0, 12.0, 12.0])
    d["SC"] = 10.0
    d["TC"] = np.array([11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1,
                        2, 3, 4, 5, 6, 7, 8, 9, 8, 7, 6, 5, 4, 3, 2, 1,
                        2, 3, 4, 5, 6, 7, 8, 9, 8, 7, 6, 5, 4, 3, 2, 1,
                        2, 3, 4, 5, 6, 7, 8, 9, 8, 7, 6, 5, 4, 3, 2, 1,
                        2, 3], dtype=float)
    d["precList"] = np.array([
        [1, 2], [2, 3], [3, 7], [4, 5], [5, 6], [6, 7], [7, 8], [7, 10],
        [7, 13], [7, 16], [8, 9], [9, 17], [10, 11], [11, 12], [12, 17],
        [13, 14], [14, 15], [17, 61], [18, 19], [19, 20], [20, 21],
        [20, 24], [20, 26], [21, 22], [22, 23], [23, 27], [24, 25],
        [25, 27], [27, 53], [28, 29], [29, 30], [30, 31], [30, 34],
        [31, 32], [32, 33], [33, 49], [34, 49], [35, 36], [36, 37],
        [37, 38], [38, 42], [39, 40], [40, 41], [41, 42], [42, 43],
        [43, 44], [44, 45], [44, 47], [44, 48], [45, 46], [45, 49],
        [47, 49], [48, 49], [49, 50], [50, 53], [51, 52], [52, 53],
        [53, 54], [54, 55], [54, 57], [54, 59], [55, 56], [56, 61],
        [57, 58], [58, 61], [59, 60], [60, 61]],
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
    # Elevated exposure for selected tasks on one limb only.
    hotR = [5, 24, 39]           # data.hotR (MATLAB 1-based) -> right limb
    hotL = [16, 31, 59]          # data.hotL (MATLAB 1-based) -> left limb
    for k in hotR:
        rate[k - 1, :, 0] = 38.0
        Ff[k - 1, :, 0] = 0.60
        Fp[k - 1, :, 0] = 0.75
    for k in hotL:
        rate[k - 1, :, 1] = 36.0
        Ff[k - 1, :, 1] = 0.60
        Fp[k - 1, :, 1] = 0.75
    rate[dd == 0] = 0.0         # data.rate(data.d==0)=0  (before a is built)

    # ---- unweighted action counts; q and station recovery applied at aggregation
    active = dd > 0
    a = np.zeros_like(dd)
    a[active] = np.maximum(1.0, np.floor(rate[active] * dd[active] + 0.5 + 1e-9))
    b = 30.0 * Ff * Fp * Fa * dd
    assert np.all(a[~active] == 0) and np.all(b[~active] == 0)
    assert np.all(np.isfinite(a[active])) and np.all(a[active] > 0)
    assert np.all(np.isfinite(b[active])) and np.all(b[active] > 0)
    d["a"], d["b"] = a, b
    d["d_minutes"] = dd
    return d
