"""1:1 Python port of prepare_line.m, u_side.m, ga_decoder.m, validate_start.m.

Indexing note
------------
MATLAB uses column-major linear indexing: linear index ``i + j*n`` for
0-based row ``i``, column ``j``.  Everywhere the MATLAB source uses
``find``/``p(u)``/``a(u,:)`` on an ``n x m`` matrix we convert explicitly
with ``row = idx % n`` and ``col = idx // n`` instead of relying on
``numpy.reshape(order=...)``, which makes the mapping obvious and
reviewable.
"""

import numpy as np


# --------------------------------------------------------------------------
# prepare_line.m
# --------------------------------------------------------------------------
def prepare_line(d):
    """Close precedence, build per-model reachability and ready-set data."""
    d = dict(d)
    n, m = d["t"].shape
    exist = d["t"] > 0
    d["exist"] = exist

    # Warshall transitive closure -- identical to the MATLAB in-place loop.
    P = np.zeros((n, n), dtype=bool)
    E = d["precList"]
    if E.size:
        P[E[:, 0] - 1, E[:, 1] - 1] = True
    for i in range(n):
        P = P | (P[:, i][:, None] & P[i, :][None, :])
    assert not np.any(np.diag(P)), "Precedence cycle."

    is_ = np.zeros((n, n, m), dtype=bool)
    dP = [None] * m
    for j in range(m):
        u = exist[:, j]
        C = P & (u[:, None] & u[None, :])
        dP[j] = C
        Cc = C.astype(np.int64)
        is_[:, :, j] = C & ~((Cc @ Cc) > 0)      # immediate (reduced) arcs
    d["P"] = dP

    # d.in(i,j) / d.out(i,j): counts of immediate predecessors / successors.
    ip = np.transpose(is_, (1, 0, 2))
    d["in"] = ip.sum(axis=1).astype(float)        # n x m
    d["out"] = is_.sum(axis=1).astype(float)      # n x m

    # Successor / predecessor update planes used by the decoder loop:
    #   PREV[i][a,j] = 1 iff i immediately precedes a in model j
    #   NEXT[i][a,j] = 1 iff a immediately precedes i in model j
    d["PREV"] = is_
    d["NEXT"] = np.transpose(is_, (1, 0, 2))

    d["active"] = np.flatnonzero(exist.flatten(order="F"))   # MATLAB find(d.exist)
    d["models"] = [np.flatnonzero(exist[i, :]) for i in range(n)]
    if "joint" not in d:
        d["joint"] = True

    # Optimistic lower bound on residual if ALL active models share a station.
    split = np.zeros(n, dtype=bool)
    key = np.ones(n, dtype=np.int64)
    for i in range(n):
        js = d["models"][i]
        if js.size == 0:
            continue
        key[i] = js[min(1, js.size - 1)]          # js(min(2,numel(js))), 0-based
    eps = np.finfo(float).eps
    for r in range(2):
        R = d["a"][:, :, r] - d["OCRA_max"] * d["Fr"].max() * d["b"][:, :, r]
        rate = np.vstack([np.zeros((1, m)), R / np.maximum(d["t"], eps)]).min(axis=0)
        lower = R + (d["c"][None, :] - d["t"]) * rate[None, :]
        split = split | ((lower @ d["q"]) > d["tol"])
    d["split"] = split
    d["key"] = key

    assert np.all(d["Fr"] > 0) and np.all(np.isfinite(d["Fr"]))
    assert np.all(d["c"] >= d["t"].max(axis=0)), "Invalid recovery or cycle time."
    return d


# --------------------------------------------------------------------------
# u_side.m
# --------------------------------------------------------------------------
def u_side(p, C):
    """U-line side check.  ``C(g,h)`` denotes reachability."""
    p = np.asarray(p, dtype=float)
    dec = C & (p[:, None] > p[None, :])
    y = dec.any(axis=0)
    y = y | C[y, :].any(axis=0)
    inc = C & (p[:, None] < p[None, :])
    ok = (not inc[y, :].any()) and (not C[np.ix_(y, ~y)].any())
    return ok, y


# --------------------------------------------------------------------------
# ga_decoder.m
# --------------------------------------------------------------------------
def ga_decoder(chrom, d):
    """Random-key constructive decoder.  Returns ``(s, ok)``."""
    if "P" not in d:
        d = prepare_line(d)
    n, m = d["t"].shape
    K = d["nStationsMax"]

    # --- exact capacity grid (New19/61/111 only; New22 has no timeScale) --
    # MATLAB has value semantics: the scaled copy lives and dies inside this
    # call, so the caller's `d` must not be touched -> copy the dict.
    # Exposure counts a/b stay in minutes, only t and c are scaled.
    scale = 1.0
    ts = d.get("timeScale", 1)
    if ts is not None and ts > 1:
        d = dict(d)
        scale = float(ts)
        tt = d["t"] * scale
        cc = d["c"] * scale
        assert np.all(np.abs(tt - np.floor(tt + 0.5)) < 1e-9) and \
            np.all(np.abs(cc - np.floor(cc + 0.5)) < 1e-9), \
            "Input times do not match timeScale."
        d["t"] = np.floor(tt + 0.5)
        d["c"] = np.floor(cc + 0.5)

    assert chrom.shape == (n, m) and np.all(np.isfinite(chrom)), "Bad keys."

    exist = d["exist"]
    priority = (chrom * exist).sum(axis=1) / np.maximum(1, exist.sum(axis=1))
    left = exist.any(axis=1)
    p = np.zeros((n, m))
    T = np.zeros((K, m))
    inn = d["in"].copy()
    out = d["out"].copy()
    z = 0.0
    tol, SC, TC = d["tol"], d["SC"], d["TC"]
    t, c = d["t"], d["c"]
    models, split, key_, joint = d["models"], d["split"], d["key"], d["joint"]

    s = {"feasible": False, "cost": np.inf, "station_model": np.zeros((n, m)),
         "moves": 0, "initialViolation": np.inf, "nStations": 0}

    for _step in range(int(left.sum())):
        ready = np.flatnonzero(left & ((inn == 0) | (out == 0)).all(axis=1))
        if ready.size == 0:
            return s, False
        i = int(ready[np.argmin(priority[ready])])       # first minimum, as MATLAB

        js = models[i]
        first = np.zeros(m)
        for jj in js:
            C = d["P"][jj]
            lo = np.inf
            if inn[i, jj] == 0:
                v = p[C[:, i], jj]
                lo = max(1.0, float(v.max())) if v.size else 1.0
            if out[i, jj] == 0:
                v = p[C[i, :], jj]
                cand = max(1.0, float(v.max())) if v.size else 1.0
                lo = min(lo, cand)
            k = lo
            while k <= z and T[int(k) - 1, jj] + t[i, jj] > c[jj]:
                k += 1
            if k > K:
                return s, False
            first[jj] = k

        # Plan the entire row BEFORE committing any assignment. No local search.
        ks = first[js].copy()
        hi = ks.max()
        key = chrom[i, key_[i]]
        if joint and js.size > 1:
            if split[i] and np.all(ks == hi) and hi < K:
                later = chrom[i, js] > 0.5
                if later.all() or not later.any():
                    later = np.arange(1, js.size + 1) > np.floor(js.size / 2)
                group = js[later]
                k = hi + 1
                while k <= z and np.any(T[int(k) - 1, group] + t[i, group] > c[group]):
                    k += 1
                if k <= K:
                    ks[later] = k
            elif (not split[i]) and np.any(ks != hi) and key < 0.9:
                k = hi
                while k <= z and np.any(T[int(k) - 1, js] + t[i, js] > c[js]):
                    k += 1
                if k <= z or k == hi or (k <= K and key * SC < 0.9 * TC[i] * (np.unique(ks).size - 1)):
                    ks[:] = k

        p[i, js] = ks
        z = max(z, float(ks.max()))
        for jj in js:
            T[int(p[i, jj]) - 1, jj] += t[i, jj]
        left[i] = False
        inn -= d["PREV"][i]
        out -= d["NEXT"][i]

    # ---- linear residual of the ratio constraint, in weighted actions ------
    u = d["active"]
    ur, uc = u % n, u // n
    # p stores 1-based station numbers (as in MATLAB).  pos is the 0-based
    # station index of every active (task, model) pair, so it can be used
    # directly to index D, F, H, T and old -- all of which are 0-based.
    pos = p[ur, uc].astype(int) - 1                      # k,
    qv = np.tile(d["q"], (n, 1))[ur, uc]                # q at each active pair
    A = d["a"][ur, uc] * qv[:, None]
    B = d["b"][ur, uc] * qv[:, None]
    zz = int(z)
    F = d["Fr"][:zz]
    H = (np.arange(zz)[:, None] == pos[None, :]).astype(float)
    D = H @ A - d["OCRA_max"] * (F[:, None] * (H @ B))
    s["initialViolation"] = max(0.0, float(D.max()))

    # bounded local repair: single moves only, never overload capacity
    for pass_ in range(1, d["repairLimit"] + 1):
        if np.all(D <= tol):
            break
        old = np.maximum(0.0, D - tol).sum(axis=1)
        gain, chosen, bestDelta, target = 0.0, -1, np.inf, -1
        src = D[pos, :] - A + d["OCRA_max"] * (F[pos][:, None] * B)
        src_v = np.maximum(0.0, src - tol).sum(axis=1)
        for kk in range(zz):
            dst = D[kk, :][None, :] + A - d["OCRA_max"] * F[kk] * B
            g = old[pos] + old[kk] - src_v - np.maximum(0.0, dst - tol).sum(axis=1)
            loadAfter = T[kk, uc] + t[ur, uc]
            cand = np.flatnonzero((pos != kk) & (g > 0) & (loadAfter <= c[uc]))
            for h in cand:
                if g[h] < gain:
                    continue
                ti, tj = int(ur[h]), int(uc[h])
                row = p[ti, :]                            # 1-based station numbers
                delta = TC[ti] * (float(not np.any(row == kk + 1))
                                  - float(np.count_nonzero(row == pos[h] + 1) == 1))
                if g[h] == gain and delta >= bestDelta:
                    continue
                v = p[:, tj].copy()
                v[ti] = kk + 1
                if not u_side(v, d["P"][tj])[0]:
                    continue
                gain, chosen, target, bestDelta = float(g[h]), int(h), kk, float(delta)
        if chosen < 0:
            break
        h = chosen
        frm = int(pos[h])
        tj = int(uc[h])
        tv = t[ur[h], uc[h]]
        T[frm, tj] -= tv
        T[target, tj] += tv
        p[ur[h], uc[h]] = target + 1                     # p stays 1-based
        pos[h] = target
        s["moves"] = pass_
        H[frm, h] = 0.0
        H[target, h] = 1.0
        D = H @ A - d["OCRA_max"] * (F[:, None] * (H @ B))

    zz = int(pos.max()) + 1
    H = H[:zz, :]
    s["nStations"] = zz
    s["station_model"] = p.copy()
    time_used = T[:zz, :]
    ct_ok = time_used <= c[None, :]          # both still on the scaled grid
    time_used = time_used / scale            # report in minutes, as MATLAB does
    ATA = H @ A
    RTA = d["Fr"][:zz][:, None] * (H @ B)
    s["time_used"], s["ct_ok"], s["ATA"], s["RTA"] = time_used, ct_ok, ATA, RTA
    ocra_station = np.full((zz, 2), np.nan)
    mask = RTA > 0
    ocra_station[mask] = ATA[mask] / RTA[mask]
    s["ocra_station"] = ocra_station
    s["excess"] = ATA - d["OCRA_max"] * RTA
    if np.any(s["excess"] > tol) or not np.all(ct_ok):
        return s, False
    for j in range(m):
        if not u_side(p[:, j], d["P"][j])[0]:
            return s, False

    # count distinct positive station indices per task
    rows = np.sort(p, axis=1)
    tau = ((rows > 0) & (rows != np.hstack([np.zeros((n, 1)), rows[:, :-1]]))).sum(axis=1)
    s["cost"] = float(SC * zz + TC @ tau)
    s["feasible"] = True
    return s, True


# --------------------------------------------------------------------------
# validate_start.m
# --------------------------------------------------------------------------
def validate_start(p, d):
    """Recompute cost from positions, not from the decoder's reported totals."""
    d = prepare_line(d)              # already returns a fresh dict
    n, m = d["t"].shape

    # exact capacity grid -- mirrors ga_decoder's timeScale block
    scale = 1.0
    ts = d.get("timeScale", 1)
    if ts is not None and ts > 1:
        scale = float(ts)
        tt = d["t"] * scale
        cc = d["c"] * scale
        assert np.all(np.abs(tt - np.floor(tt + 0.5)) < 1e-9) and \
            np.all(np.abs(cc - np.floor(cc + 0.5)) < 1e-9), \
            "Input times do not match timeScale."
        d["t"] = np.floor(tt + 0.5)
        d["c"] = np.floor(cc + 0.5)

    p = np.asarray(p, dtype=float)
    assert p.shape == (n, m) and np.all(np.isfinite(p)) and np.all(p == np.fix(p))
    exist = d["exist"]
    assert np.all(p[exist] >= 1) and np.all(p[exist] <= d["nStationsMax"])
    assert np.all(p[~exist] == 0)
    z = int(p.max())
    y_out = np.zeros((n, m), dtype=bool)
    dup = np.zeros((n, z), dtype=bool)
    time = np.zeros((z, m))
    ATA = np.zeros((z, 2))
    RTA = np.zeros((z, 2))
    for j in range(m):
        g, h = np.nonzero(d["P"][j])
        y = np.zeros(n, dtype=bool)
        y[h[p[g, j] > p[h, j]]] = True
        y[h[y[g]]] = True
        assert np.all(y[g].astype(int) <= y[h].astype(int)), "U-line violation."
        assert np.all((p[g, j] <= p[h, j]) | y[h]), "U-line violation."
        assert np.all((p[h, j] <= p[g, j]) | (~y[g])), "U-line violation."
        y_out[:, j] = y
        for i in np.flatnonzero(exist[:, j]):
            k = int(p[i, j]) - 1
            dup[i, k] = True
            time[k, j] += d["t"][i, j]
            ATA[k, :] += d["q"][j] * d["a"][i, j, :]
            RTA[k, :] += d["q"][j] * d["Fr"][k] * d["b"][i, j, :]
    assert np.all(time <= d["c"][None, :]), "Cycle time violation."
    time = time / scale                        # back to minutes, as MATLAB
    assert np.all(ATA - d["OCRA_max"] * RTA <= d["tol"]), "OCRA violation."
    return {"cost": float(d["SC"] * z + d["TC"] @ dup.sum(axis=1)),
            "nStations": z, "y": y_out, "dup": dup, "time": time,
            "ATA": ATA, "RTA": RTA}
