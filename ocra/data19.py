"""Instance data for the 19-task / 3-model mixed-model U-line.

Direct transcription of Dr.MoodiFiles\\New19Tasks\\Data.m.
Synthetic bilateral OCRA inputs -- NOT measurements.
"""

import numpy as np


def load_data19(ocra_max=2.0, repair_limit=3, joint=True, complement=True, tol=1e-6):
    """Return the raw instance dict, exactly as Data.m builds it."""
    n, m = 19, 3
    d = {}
    d["nTasks"] = n
    d["nModels"] = m
    d["timeScale"] = 10            # exact capacity units per minute
    d["t"] = np.array([
        [0.5, 0.0, 1.0],
        [0.4, 0.8, 1.2],
        [0.0, 0.2, 0.4],
        [0.4, 0.0, 0.0],
        [0.2, 0.2, 0.2],
        [0.2, 0.0, 0.0],
        [0.4, 0.5, 0.6],
        [0.0, 0.5, 0.5],
        [0.4, 0.3, 0.2],
        [0.0, 0.0, 0.2],
        [0.3, 0.3, 0.3],
        [0.1, 0.3, 0.5],
        [0.1, 0.0, 0.1],
        [0.2, 0.2, 0.2],
        [0.7, 1.0, 1.5],
        [0.0, 0.1, 0.0],
        [0.5, 0.5, 0.0],
        [0.3, 0.5, 0.3],
        [0.4, 0.3, 0.0]], dtype=float)
    d["q"] = np.array([0.33, 0.33, 0.34])
    d["c"] = np.array([0.9, 1.0, 1.5])
    d["SC"] = 10.0
    d["TC"] = np.array([11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1,
                        2, 3, 4, 5, 6, 7, 8, 9], dtype=float)
    d["precList"] = np.array([
        [1, 6], [1, 7], [2, 7], [2, 8], [2, 9], [3, 9], [3, 10], [3, 16],
        [4, 11], [5, 11], [7, 12], [8, 12], [9, 15], [11, 13], [11, 14],
        [11, 16], [12, 15], [13, 17], [14, 18], [14, 19], [17, 19]],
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

    # ---- synthetic exposure profiles: (task, model, limb); 1=R, 2=L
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
    # Elevated exposure for selected tasks on one limb only: hotR=[7], hotL=[11].
    hotR = [7]
    hotL = [11]
    rate[np.asarray(hotR) - 1, :, 0] = 38
    Ff[np.asarray(hotR) - 1, :, 0] = 0.60
    Fp[np.asarray(hotR) - 1, :, 0] = 0.75
    rate[np.asarray(hotL) - 1, :, 1] = 36
    Ff[np.asarray(hotL) - 1, :, 1] = 0.60
    Fp[np.asarray(hotL) - 1, :, 1] = 0.75
    rate[dd == 0] = 0                                    # data.rate(data.d==0)=0

    # ---- unweighted action counts; q and station recovery applied at aggregation
    active = dd > 0
    a = np.zeros_like(dd)
    # data.a(active) = max(1, floor(rate.*d + 0.5 + 1e-9))
    a[active] = np.maximum(1.0, np.floor(rate[active] * dd[active] + 0.5 + 1e-9))
    b = 30.0 * Ff * Fp * Fa * dd
    assert np.all(a[~active] == 0) and np.all(b[~active] == 0)
    assert np.all(np.isfinite(a[active])) and np.all(a[active] > 0)
    assert np.all(np.isfinite(b[active])) and np.all(b[active] > 0)
    d["a"], d["b"] = a, b
    d["d"] = dd
    d["d_minutes"] = dd
    return d
