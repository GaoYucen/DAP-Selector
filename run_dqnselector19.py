import time
import numpy as np
import pandas as pd
from pathlib import Path
from np_core import score, ix, ptr
from bench_realistic19 import REGIMES, make_regime_graph

def dqnselector_features(a):
    """Faithful SIGIR 2024 DQNSelector dual-embedding features:
    - Social branch s_v: out-degree, weighted out-degree, 2-hop reachability proxy.
    - Spatial branch r_v: PIIC on raw participation p_v^i * q_v^i (WITHOUT demand normalization 1/d_i,
      which is the exact SIGIR'24 formulation before TMC demand alignment).
    """
    # Social features (s_v)
    wdeg = np.zeros(a.n, dtype=np.float64)
    np.add.at(wdeg, a.src, a.p)
    deg = np.bincount(a.src, minlength=a.n).astype(np.float64)
    hop2 = np.zeros(a.n, dtype=np.float64)
    np.add.at(hop2, a.src, a.p * wdeg[a.dst])

    # Spatial features (r_v): raw coverage mass without demand scaling d_i (as in SIGIR'24)
    # Approximate raw participation by removing uniform column-scale differences across regions
    col_scale = np.maximum(a.X.mean(0, keepdims=True), 1e-12)
    X_raw = a.X / col_scale  # uncalibrated raw participation proxy (ignores demand d_i)
    AX_raw = np.zeros_like(X_raw)
    np.add.at(AX_raw, a.src, a.p[:, None] * X_raw[a.dst])
    R = X_raw + AX_raw
    r_pool = R[a.pool]

    F = np.column_stack([
        np.log1p(deg[a.pool]),
        np.log1p(wdeg[a.pool]),
        np.log1p(hop2[a.pool]),
        r_pool.mean(1),
        r_pool.std(1),
        r_pool.max(1),
        (r_pool > np.median(r_pool)).mean(1),
    ])
    return F, r_pool

class SIGIRGatedQNet:
    """Gated Dual-Embedding Q-Network (DQNSelector, ACM SIGIR 2024)."""
    def __init__(self, d_s=3, d_r=4, seed=2024):
        rng = np.random.default_rng(seed)
        self.Ws = rng.normal(0, 0.3, (d_s, 16)); self.bs = np.zeros(16)
        self.Wr = rng.normal(0, 0.3, (d_r, 16)); self.br = np.zeros(16)
        self.Wg = rng.normal(0, 0.3, (32, 16));  self.bg = np.zeros(16)
        self.Wo = rng.normal(0, 0.3, (17, 1));   self.bo = np.zeros(1)
        self.mu = np.zeros(d_s + d_r); self.sd = np.ones(d_s + d_r)

    def _forward(self, Xn, state_col):
        hs = np.tanh(Xn[:, :3] @ self.Ws + self.bs)
        hr = np.tanh(Xn[:, 3:] @ self.Wr + self.br)
        g = 1.0 / (1.0 + np.exp(-np.clip(np.hstack([hs, hr]) @ self.Wg + self.bg, -20, 20)))
        fused = g * hs + (1.0 - g) * hr
        z = np.hstack([fused, state_col[:, None]])
        q = (z @ self.Wo + self.bo).ravel()
        return q, (hs, hr, g, fused, z)

    def fit(self, X, state_col, y, epochs=350, lr=0.01):
        self.mu = X.mean(0); self.sd = np.maximum(X.std(0), 1e-3)
        Xn = np.clip((X - self.mu) / self.sd, -4.0, 4.0)
        yn = (y - y.mean()) / max(y.std(), 1e-6)
        params = [self.Ws, self.bs, self.Wr, self.br, self.Wg, self.bg, self.Wo, self.bo]
        m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
        n = len(Xn)
        for ep in range(1, epochs + 1):
            q, (hs, hr, g, fused, z) = self._forward(Xn, state_col)
            dq = (q - yn) / n
            gWo = z.T @ dq[:, None] + 1e-3 * self.Wo
            gbo = np.array([dq.sum()])
            dfused = dq[:, None] @ self.Wo[:16].T
            dg = dfused * (hs - hr) * g * (1.0 - g)
            dhs = (dfused * g + dg @ self.Wg[:16].T) * (1.0 - hs * hs)
            dhr = (dfused * (1.0 - g) + dg @ self.Wg[16:].T) * (1.0 - hr * hr)
            gWg = np.hstack([hs, hr]).T @ dg + 1e-3 * self.Wg; gbg = dg.sum(0)
            gWs = Xn[:, :3].T @ dhs + 1e-3 * self.Ws; gbs = dhs.sum(0)
            gWr = Xn[:, 3:].T @ dhr + 1e-3 * self.Wr; gbr = dhr.sum(0)
            for i, (p, gr) in enumerate(zip(params, [gWs, gbs, gWr, gbr, gWg, gbg, gWo, gbo])):
                m[i] = 0.9 * m[i] + 0.1 * gr; v[i] = 0.999 * v[i] + 0.001 * (gr * gr)
                p -= lr * (m[i] / (1 - 0.9 ** ep)) / (np.sqrt(v[i] / (1 - 0.999 ** ep)) + 1e-8)

    def predict(self, X, state_col):
        Xn = np.clip((X - self.mu) / self.sd, -4.0, 4.0)
        q, _ = self._forward(Xn, state_col)
        return q

def train_dqn(tr_paths):
    Xs, Ss, ys = [], [], []
    rng = np.random.default_rng(2024)
    for p in tr_paths[:8]:
        for rname, ps, xs, skew in REGIMES:
            a = make_regime_graph(p, ps, xs, skew)
            F, r_pool = dqnselector_features(a)
            # SIGIR'24 reward: raw uncalibrated coverage + social influence proxy
            raw_val = r_pool.sum(1)
            Xs.append(F); Ss.append(np.zeros(a.m)); ys.append(raw_val)
            ov = rng.uniform(0.0, 0.9, size=a.m)
            Xs.append(F); Ss.append(ov); ys.append(raw_val * (1.0 - 0.65 * ov))
    net = SIGIRGatedQNet()
    net.fit(np.vstack(Xs), np.concatenate(Ss), np.concatenate(ys))
    return net

def select_dqn(a, k, net):
    t0 = time.perf_counter()
    F, r_pool = dqnselector_features(a)
    r_norm = r_pool / np.maximum(np.linalg.norm(r_pool, axis=1, keepdims=True), 1e-12)
    sim_acc = np.zeros(a.m, dtype=np.float64)
    avail = np.ones(a.m, dtype=bool)
    order = np.empty(k, dtype='i')
    for step in range(k):
        ov = sim_acc / max(step, 1) if step > 0 else np.zeros(a.m)
        q = net.predict(F, ov)
        q[~avail] = -1e18
        best = int(np.argmax(q))
        order[step] = best
        avail[best] = False
        sim_acc += np.maximum(0.0, r_norm @ r_norm[best])
    return order, (time.perf_counter() - t0) * 1000.0

def main():
    tr_paths = sorted(Path('train/inputs').glob('*.npz'))
    cf_paths = sorted(Path('confirm/inputs').glob('*.npz'))
    te_paths = sorted(Path('fresh/inputs').glob('*.npz'))

    t0 = time.perf_counter()
    net = train_dqn(tr_paths)
    print(f"Trained SIGIR'24 DQNSelector in {time.perf_counter()-t0:.2f}s", flush=True)

    rows = []
    for sp, paths in [('confirm', cf_paths), ('test', te_paths)]:
        ts = time.perf_counter()
        for p in paths:
            key = p.stem
            for rname, ps, xs, skew in REGIMES:
                a = make_regime_graph(p, ps, xs, skew)
                O, meta = [], []
                for k in [60, 180]:
                    b, tm = select_dqn(a, k, net)
                    O.append(b); meta.append([sp, key, rname, a.m, k, 'DQNSelector', tm])
                ecs = 100.0 * np.mean([score(a.evaluate(O, 1000, 106081 + i), 1) for i in range(2)], 0)
                d = pd.DataFrame(meta, columns=['split', 'key', 'regime', 'm', 'k', 'method', 'ms'])
                d['ec'] = ecs
                rows.append(d)
        print(f"[DQNSelector {sp:7s}] {len(paths)} graphs done ({time.perf_counter()-ts:.1f}s)", flush=True)
    df = pd.concat(rows, ignore_index=True)
    df.to_csv('dqnselector_sigir24.csv', index=False)

    r_ord = [r[0] for r in REGIMES]
    for sp in ['confirm', 'test']:
        sub = df[df['split'] == sp]
        piv_ec = sub.pivot_table(index='regime', values='ec', aggfunc='mean')['ec']
        print(f"[{sp.upper()}] DQNSelector (SIGIR'24): " + " | ".join(f"{r}={piv_ec[r]:.3f}%" for r in r_ord) + f" | Mean={sub['ec'].mean():.3f}% | ms={sub['ms'].mean():.2f}")

if __name__ == '__main__':
    main()
