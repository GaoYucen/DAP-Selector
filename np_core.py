import numpy as np, pandas as pd, ctypes as c, time, sys
from pathlib import Path
from design import make

import platform
_ext = 'dylib' if platform.system() == 'Darwin' else 'so'
_lib_candidates = [Path(__file__).resolve().parent / 'cpp' / f'batch.{_ext}', Path(f'./batch.{_ext}')]
_lib_path = next((str(q) for q in _lib_candidates if q.exists()), str(_lib_candidates[0]))
ix = c.CDLL(_lib_path)
P = c.c_void_p; I = c.c_int; D = c.c_double
now = time.perf_counter

for key, ret, args in [
    ('drop', None, [P]),
    ('nrows', I, [P]),
    ('evaluate', None, [I, I, P, P, P, P, I, P, P, P]),
    ('build', P, [I, I, I, P, I, I, P, P, P, P, I, P]),
    ('piic', None, [I, I, I, I, P, I, P, P, P, P, P, I]),
    ('sweep', None, [P, I, P, I, P]),
    ('visits', c.c_longlong, [P]),
    ('value', None, [P, I, P, P]),
    ('safe', None, [P, I, P, P, P, I, P]),
    ('onDemand', None, [P, I, P]),
    ('onDemandPP', None, [P, I, P]),
    ('prior', None, [I, I, I, P, P]),
    ('prepare_pool', None, [I, I, I, P, I, P, P, P, P, P]),
    ('rr_select', None, [I, I, I, P, I, P, P, P, I, I, P]),
    ('oneround_bwa', None, [I, I, I, P, I, P, P, P, I, I, I, P]),
    ('appendbatch', None, [P, P, I, I]),
]:
    fn = getattr(ix, key)
    fn.argtypes = args
    fn.restype = ret

def ptr(*xs):
    return [x.ctypes.data for x in xs]

def score(y, f=1):
    return np.minimum(1, y / f).mean(axis=-1)

def worlds(E, W, seed, bal):
    ids = make(E[:, 2], W, seed, bal)
    return np.concatenate(ids).astype('i'), np.cumsum([0] + list(map(len, ids))).astype('i')

class Graph:
    def __init__(self, p):
        a = np.load(p)
        self.pool = np.ascontiguousarray(a['pool'], dtype='i')
        self.X = np.ascontiguousarray(a['X'], dtype='d')
        self.E = a['edges']
        self.src, self.dst = np.ascontiguousarray(self.E[:, :2].T, dtype='i')
        self.p = np.ascontiguousarray(self.E[:, 2], dtype='d')
        self.n = len(self.X)
        self.m = len(self.pool)
        self.args = (self.n, self.m, 100)
        self.e = (len(self.E), *ptr(self.src, self.dst, self.p, self.X))
        assert self.X.shape == (self.n, 100) and self.m <= 1216 and len(set(self.pool)) == self.m

    def build(self, W, seed=14717):
        assert 0 < W <= 128
        z = np.zeros(1)
        t = now()
        g = ix.build(*self.args, *ptr(self.pool), W, *self.e, seed, *ptr(z))
        return g, now() - t, z[0]

    def value(self, g, o):
        y = np.empty(100)
        ix.value(g, len(o), *ptr(o, y))
        return score(y, 1)

    def evaluate(self, orders, W=1000, seed=71778, balanced=False):
        v, b = worlds(self.E, W, seed, balanced)
        o = self.pool[np.concatenate(orders)]
        beg = np.cumsum([0] + list(map(len, orders))).astype('i')
        counts = np.zeros((len(orders), self.n), 'i')
        ix.evaluate(self.n, W, *ptr(self.src, self.dst, b, v), len(orders), *ptr(o, beg, counts))
        return (counts / W) @ self.X

def prepare(a):
    t = now()
    P_mat = np.empty((a.m, 100), dtype='d')
    ix.prepare_pool(a.n, a.m, 100, *ptr(a.pool), len(a.E), *ptr(a.src, a.dst, a.p, a.X, P_mat))
    tt = now() - t
    return P_mat, tt, None

def start(a, P_mat, k):
    o = np.empty(k, 'i')
    t = now()
    ix.prior(a.m, 100, k, *ptr(P_mat, o))
    return o, (now() - t) * 1000

def scan(g, o, order, mask, flag=4):
    b = o.copy()
    z = np.zeros(3)
    ma = mask.copy()
    t = now()
    ix.safe(g, len(o), *ptr(b, order, ma), flag, *ptr(z))
    return b, (now() - t) * 1000, z

def pre_features(a, P_mat, o, k):
    """Extract rich pre-propagation features (zero live-edge worlds built)."""
    pred = P_mat[o].sum(0)
    top_sum = P_mat[o].sum(1)
    all_sum = P_mat.sum(1)
    x_pool = a.X[a.pool]
    x_sum = x_pool.sum(1)
    prop_ratio = np.maximum(all_sum - x_sum, 0) / np.maximum(all_sum, 1e-12)
    peak = P_mat.max(0)
    # 16 pre-propagation features
    return np.array([
        k / a.m,                              # 0: budget ratio
        a.m / 1200.0,                         # 1: pool scale
        a.n / 3000.0,                         # 2: graph node scale
        len(a.E) / a.n,                       # 3: avg out-degree
        a.p.mean(),                           # 4: mean edge prob
        a.p.std(),                            # 5: std edge prob
        (pred >= 1.0).mean(),                 # 6: PIIC predicted saturation rate
        np.minimum(pred, 1.0).mean(),         # 7: PIIC predicted EC
        np.abs(pred - 1.0).mean(),            # 8: PIIC distance to saturation
        np.log1p(pred).mean(),                # 9: PIIC log-service
        (peak >= 1.0).mean(),                 # 10: single-node peak saturation
        top_sum.mean() / np.maximum(all_sum.mean(), 1e-12),  # 11: top-k vs pool ratio
        all_sum.std() / np.maximum(all_sum.mean(), 1e-12),   # 12: pool utility CV
        prop_ratio[o].mean(),                 # 13: propagated share of top-k
        np.minimum(P_mat.sum(0), 1.0).mean(), # 14: total pool EC capacity
        np.log1p(P_mat.sum(0)).mean(),        # 15: total pool log capacity
    ], dtype=np.float64)
