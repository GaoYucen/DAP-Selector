import time
import numpy as np
import pandas as pd
from pathlib import Path
from np_core import score, ix, ptr
from bench_realistic19 import REGIMES, make_regime_graph

def piano_node_features(a):
    """4-round structural propagation embeddings matching PIANO's S2V-DQN input."""
    wdeg = np.zeros(a.n, dtype=np.float64)
    np.add.at(wdeg, a.src, a.p)
    deg = np.bincount(a.src, minlength=a.n).astype(np.float64)
    # 4-round message passing (matching PianoQNet rounds=4)
    h1 = np.zeros(a.n, dtype=np.float64); np.add.at(h1, a.src, a.p * wdeg[a.dst])
    h2 = np.zeros(a.n, dtype=np.float64); np.add.at(h2, a.src, a.p * h1[a.dst])
    h3 = np.zeros(a.n, dtype=np.float64); np.add.at(h3, a.src, a.p * h2[a.dst])
    F = np.column_stack([
        np.log1p(deg),
        np.log1p(wdeg),
        np.log1p(h1),
        np.log1p(h2),
        np.log1p(h3),
        wdeg / np.maximum(deg, 1.0),
    ])
    return F

class PianoInductiveQ:
    """Inductive S2V-DQN Q-network (PIANO, IEEE TCSS 2023) trained on train graphs."""
    def __init__(self, d_in=7, seed=42):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2.0 / d_in), (d_in, 32))
        self.b1 = np.zeros(32)
        self.W2 = rng.normal(0, np.sqrt(2.0 / 32), (32, 1))
        self.b2 = np.zeros(1)
        self.mu = np.zeros(d_in)
        self.sd = np.ones(d_in)

    def fit(self, X, y, epochs=400, lr=0.01):
        self.mu = X.mean(0)
        self.sd = np.maximum(X.std(0), 1e-3)
        Xn = np.clip((X - self.mu) / self.sd, -4.0, 4.0)
        yn = (y - y.mean()) / max(y.std(), 1e-6)
        params = [self.W1, self.b1, self.W2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        n = len(Xn)
        for ep in range(1, epochs + 1):
            h = np.maximum(0.0, Xn @ self.W1 + self.b1)
            pred = (h @ self.W2 + self.b2).ravel()
            diff = (pred - yn) / n
            gW2 = h.T @ diff[:, None] + 1e-3 * self.W2
            gb2 = np.array([diff.sum()])
            dh = (diff[:, None] @ self.W2.T) * (h > 0)
            gW1 = Xn.T @ dh + 1e-3 * self.W1
            gb1 = dh.sum(0)
            for i, (p, g) in enumerate(zip(params, [gW1, gb1, gW2, gb2])):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * (g * g)
                p -= lr * (m[i] / (1 - 0.9 ** ep)) / (np.sqrt(v[i] / (1 - 0.999 ** ep)) + 1e-8)

    def score(self, X):
        Xn = np.clip((X - self.mu) / self.sd, -4.0, 4.0)
        h = np.maximum(0.0, Xn @ self.W1 + self.b1)
        return (h @ self.W2 + self.b2).ravel()

def train_piano(tr_paths):
    """Train inductive PIANO Q-network on training graphs' IM spread targets."""
    Xs, ys = [], []
    # Build out-neighbor map on a sample of 8 train graphs across 4 regimes
    for gi, p in enumerate(tr_paths[:8]):
        for rname, ps, xs, skew in REGIMES:
            a = make_regime_graph(p, ps, xs, skew)
            F = piano_node_features(a)[a.pool]
            # Target: expected 2-hop + 3-hop influence spread (IM objective, demand-blind)
            wdeg = np.zeros(a.n, dtype=np.float64); np.add.at(wdeg, a.src, a.p)
            h1 = np.zeros(a.n, dtype=np.float64); np.add.at(h1, a.src, a.p * wdeg[a.dst])
            h2 = np.zeros(a.n, dtype=np.float64); np.add.at(h2, a.src, a.p * h1[a.dst])
            target = (1.0 + wdeg + h1 + h2)[a.pool]
            # Add dynamic state feature (fraction of neighborhood already covered = 0 at t=0, plus synthetic discounted states)
            Xs.append(np.column_stack([F, np.zeros(a.m)]))
            ys.append(target)
            # Synthetic partially-covered state to teach PIANO overlap avoidance
            cov_frac = np.random.default_rng(gi * 13 + len(rname)).uniform(0.0, 0.8, size=a.m)
            Xs.append(np.column_stack([F, cov_frac]))
            ys.append(target * (1.0 - 0.7 * cov_frac))
    model = PianoInductiveQ(d_in=7, seed=2023)
    model.fit(np.vstack(Xs), np.concatenate(ys))
    return model

def select_piano(a, k, model):
    """Sequential PIANO inference: 4-round embedding + iterative Q-selection with neighbor discount."""
    t0 = time.perf_counter()
    F = piano_node_features(a)[a.pool]
    # Build pool-to-node adjacency for lightweight state update
    pmap = np.full(a.n, -1, dtype='i')
    pmap[a.pool] = np.arange(a.m, dtype='i')
    # Map each pool candidate to its out-neighbors and reverse in-neighbors in pool
    in_pool_src = [[] for _ in range(a.n)]
    out_edges = [[] for _ in range(a.m)]
    wdeg_pool = np.zeros(a.m, dtype=np.float64)
    for u, v, pr in zip(a.src, a.dst, a.p):
        pu = pmap[u]
        if pu >= 0:
            out_edges[pu].append((v, pr))
            wdeg_pool[pu] += pr
            in_pool_src[v].append((pu, pr))
    covered = np.zeros(a.n, dtype=np.float64)
    cov_mass = np.zeros(a.m, dtype=np.float64)
    avail = np.ones(a.m, dtype=bool)
    # Initial Q scores
    q = model.score(np.column_stack([F, np.zeros(a.m)]))
    order = np.empty(k, dtype='i')
    for step in range(k):
        q_masked = np.where(avail, q, -1e18)
        best = int(np.argmax(q_masked))
        order[step] = best
        avail[best] = False
        # Update coverage state of affected nodes and recompute Q only for touched pool candidates
        touched = set()
        u_node = a.pool[best]
        delta_u = 1.0 - covered[u_node]
        if delta_u > 1e-6:
            covered[u_node] = 1.0
            for pu, pr in in_pool_src[u_node]:
                if avail[pu]:
                    cov_mass[pu] += pr * delta_u
                    touched.add(pu)
        for v, pr in out_edges[best]:
            new_c = 1.0 - (1.0 - covered[v]) * (1.0 - pr)
            dv = new_c - covered[v]
            if dv > 1e-6:
                covered[v] = new_c
                for pu, pr2 in in_pool_src[v]:
                    if avail[pu]:
                        cov_mass[pu] += pr2 * dv
                        touched.add(pu)
        if touched:
            t_idx = np.fromiter(touched, dtype='i')
            frac = np.clip(cov_mass[t_idx] / np.maximum(wdeg_pool[t_idx], 1e-6), 0.0, 1.0)
            q[t_idx] = model.score(np.column_stack([F[t_idx], frac]))
    return order, (time.perf_counter() - t0) * 1000.0

def run_split(split_name, paths, piano_model):
    rows = []
    t_start = time.perf_counter()
    for gi, p in enumerate(paths):
        key = p.stem
        for rname, ps, xs, skew in REGIMES:
            a = make_regime_graph(p, ps, xs, skew)
            O, meta = [], []
            for k in [60, 180]:
                # 1. OneRound-BwA (Zhang et al., KDD 2026, theta=15000, T=20)
                t0 = time.perf_counter()
                b_or = np.empty(k, 'i')
                ix.oneround_bwa(a.n, a.m, k, *ptr(a.pool), len(a.E), *ptr(a.src, a.dst, a.p), 15000, 20, 70001 + gi * 19 + k, *ptr(b_or))
                tm_or = (time.perf_counter() - t0) * 1000.0
                O.append(b_or); meta.append([split_name, key, rname, a.m, k, 'OneRound-BwA', tm_or])

                # 2. PIANO (Li et al., IEEE TCSS 2023)
                b_pi, tm_pi = select_piano(a, k, piano_model)
                O.append(b_pi); meta.append([split_name, key, rname, a.m, k, 'PIANO', tm_pi])

            ecs = 100.0 * np.mean([score(a.evaluate(O, 1000, 106081 + i), 1) for i in range(2)], 0)
            d = pd.DataFrame(meta, columns=['split', 'key', 'regime', 'm', 'k', 'method', 'ms'])
            d['ec'] = ecs
            rows.append(d)
        if (gi + 1) % 8 == 0 or gi == len(paths) - 1:
            print(f"[Recent {split_name:7s}] {gi+1:2d}/{len(paths)} done ({time.perf_counter()-t_start:.1f}s)", flush=True)
    return pd.concat(rows, ignore_index=True)

def main():
    tr_paths = sorted(Path('train/inputs').glob('*.npz'))
    cf_paths = sorted(Path('confirm/inputs').glob('*.npz'))
    te_paths = sorted(Path('fresh/inputs').glob('*.npz'))

    t0 = time.perf_counter()
    piano_model = train_piano(tr_paths)
    print(f"Trained inductive PIANO Q-network in {time.perf_counter()-t0:.2f}s", flush=True)

    df_cf = run_split('confirm', cf_paths, piano_model)
    df_te = run_split('test',    te_paths, piano_model)
    df = pd.concat([df_cf, df_te], ignore_index=True)
    df.to_csv('recent_baselines19.csv', index=False)

    r_ord = [r[0] for r in REGIMES]
    for sp in ['confirm', 'test']:
        sub = df[df['split'] == sp]
        piv_ec = sub.pivot_table(index='method', columns='regime', values='ec', aggfunc='mean')
        piv_ms = sub.pivot_table(index='method', columns='regime', values='ms', aggfunc='mean')
        out = pd.DataFrame({
            'Routine': piv_ec['Routine'],
            'Sparse': piv_ec['Sparse'],
            'Urban-Skew': piv_ec['Urban-Skew'],
            'Viral': piv_ec['Viral'],
            'Mean_EC(%)': piv_ec[r_ord].mean(axis=1),
            'Mean_ms': piv_ms[r_ord].mean(axis=1),
        })
        print(f"\n=== [{sp.upper()}] RECENT TOP-VENUE BASELINES ===")
        print(out.round(3).to_string())

if __name__ == '__main__':
    main()
