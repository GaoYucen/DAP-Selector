import time
import numpy as np
import pandas as pd
from pathlib import Path
from np_core import Graph, prepare, start, scan, score, ix, ptr, pre_features

# Four realistic operational mobile crowdsensing regimes on real Gowalla & Brightkite graphs:
#   Routine   : weak word-of-mouth (p*0.25), ample off-peak capacity (X*2.0)
#   Sparse    : low-viral sparse diffusion (p*0.50), tight capacity (X*0.30) -> high MC variance
#   Urban-Skew: moderate-high diffusion (p*1.50) + 20% downtown hotspots (3x demand), 80% suburbs
#   Viral     : viral surge / emergency cascade (p*3.00 clipped at 0.95), tight capacity (X*0.15)
REGIMES = [
    ('Routine',    0.25, 2.00, False),
    ('Sparse',     0.50, 0.30, False),
    ('Urban-Skew', 1.50, 0.35, True),
    ('Viral',      3.00, 0.15, False),
]
BUDGETS = np.array([0, 16, 32, 64, 112])

def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(np.clip(z, -30, 30))
    return e / e.sum(axis=1, keepdims=True)

class PolicyNet:
    def __init__(self, d_in, d_out, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2.0 / d_in), (d_in, 32))
        self.b1 = np.zeros(32)
        self.W2 = rng.normal(0, np.sqrt(2.0 / 32), (32, d_out))
        self.b2 = np.zeros(d_out)
        self.mu = np.zeros(d_in)
        self.sd = np.ones(d_in)

    def fit(self, X, U_mat, epochs=700, lr=0.01, wd=0.01, ent_w=0.0005):
        self.mu = X.mean(0)
        self.sd = np.maximum(X.std(0), 1e-3)
        Xn = np.clip((X - self.mu) / self.sd, -4.0, 4.0)
        adv = U_mat - U_mat.mean(1, keepdims=True)
        adv = adv / np.maximum(adv.std(), 1e-6)
        params = [self.W1, self.b1, self.W2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        n = len(Xn)
        for ep in range(1, epochs + 1):
            h1 = np.tanh(Xn @ self.W1 + self.b1)
            probs = softmax(h1 @ self.W2 + self.b2)
            log_p = np.log(np.maximum(probs, 1e-12))
            e_adv = (probs * adv).sum(1, keepdims=True)
            e_ent = (probs * (log_p + 1.0)).sum(1, keepdims=True)
            dlogits = -probs * ((adv - e_adv) - ent_w * ((log_p + 1.0) - e_ent)) / n
            gW2 = h1.T @ dlogits + wd * self.W2
            gb2 = dlogits.sum(0)
            dz1 = (dlogits @ self.W2.T) * (1.0 - h1 * h1)
            gW1 = Xn.T @ dz1 + wd * self.W1
            gb1 = dz1.sum(0)
            for i, (p, g) in enumerate(zip(params, [gW1, gb1, gW2, gb2])):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * (g * g)
                p -= lr * (m[i] / (1 - 0.9 ** ep)) / (np.sqrt(v[i] / (1 - 0.999 ** ep)) + 1e-8)

    def predict_probs(self, X):
        Xn = np.clip((X - self.mu) / self.sd, -4.0, 4.0)
        h1 = np.tanh(Xn @ self.W1 + self.b1)
        return softmax(h1 @ self.W2 + self.b2)

def make_regime_graph(path, ps, xs, skew):
    a = Graph(path)
    a.p = np.ascontiguousarray(np.clip(a.E[:, 2] * ps, 0.0, 0.95), dtype='d')
    a.E = a.E.copy()
    a.E[:, 2] = a.p
    X = a.X * xs
    if skew:
        mult = np.ones(100)
        mult[:20] = 1.0 / 3.0
        mult[20:] = 1.25
        X = X * mult[None, :]
    a.X = np.ascontiguousarray(X, dtype='d')
    a.e = (len(a.E), *ptr(a.src, a.dst, a.p, a.X))
    return a

def collect_split(split_name, paths, run_extra=False):
    rows = []
    t_start = time.perf_counter()
    for gi, p in enumerate(paths):
        key = p.stem
        for rname, ps, xs, skew in REGIMES:
            a = make_regime_graph(p, ps, xs, skew)
            t_prep0 = time.perf_counter()
            P_mat, _, _ = prepare(a)
            prep_ms = (time.perf_counter() - t_prep0) * 1000.0
            pi = np.argsort(-P_mat.sum(1), kind='stable').astype('i')
            peak = P_mat.max(0)

            O = []
            meta = []
            for k in [60, 180]:  # 5% and 15% of m=1200 pool
                t_st0 = time.perf_counter()
                o0, _ = start(a, P_mat, k)
                st_ms = (time.perf_counter() - t_st0) * 1000.0
                feat = pre_features(a, P_mat, o0, k)

                for w in BUDGETS:
                    if w == 0:
                        b = o0.copy()
                        tm = prep_ms + st_ms
                    else:
                        t0 = time.perf_counter()
                        g, _, _ = a.build(int(w), -(77001 + gi * 37))
                        y0 = np.empty(100)
                        ix.value(g, len(o0), *ptr(o0, y0))
                        mask = (peak >= 1.0 - y0).astype('i')
                        b, _, _ = scan(g, o0, pi, mask, 4)
                        ix.drop(g)
                        tm = prep_ms + st_ms + (time.perf_counter() - t0) * 1000.0
                    O.append(b)
                    meta.append([split_name, key, rname, a.m, k, int(w), tm] + feat.tolist())

                if run_extra:
                    # CELF-57 and CELF-112
                    for cw in [57, 112]:
                        t0 = time.perf_counter()
                        g, _, _ = a.build(cw, -(99001 + gi * 37))
                        bc = np.empty(k, 'i')
                        ix.onDemand(g, k, *ptr(bc))
                        ix.drop(g)
                        tm_c = (time.perf_counter() - t0) * 1000.0
                        O.append(bc)
                        meta.append([split_name, key, rname, a.m, k, -cw, tm_c] + feat.tolist())

                    # Demand-blind IM-Greedy (exact uncapped influence maximization on 112 worlds, representing IMM/OPIM-C/PIANO objective)
                    t0 = time.perf_counter()
                    X_im = np.full((a.n, 100), 1e-6, dtype='d')
                    e_im = (len(a.E), *ptr(a.src, a.dst, a.p, X_im))
                    z = np.zeros(1)
                    g_im = ix.build(*a.args, *ptr(a.pool), 112, *e_im, -(99001 + gi * 37), *ptr(z))
                    b_im = np.empty(k, 'i')
                    ix.onDemand(g_im, k, *ptr(b_im))
                    ix.drop(g_im)
                    tm_im = (time.perf_counter() - t0) * 1000.0
                    O.append(b_im)
                    meta.append([split_name, key, rname, a.m, k, -999, tm_im] + feat.tolist())

            # Evaluate on 2 independent 1000-world seeds (2,000 common evaluation worlds)
            ecs = 100.0 * np.mean([score(a.evaluate(O, 1000, 106081 + i), 1) for i in range(2)], 0)
            cols = ['split', 'key', 'regime', 'm', 'k', 'W', 'ms'] + [f'x{i}' for i in range(16)]
            d = pd.DataFrame(meta, columns=cols)
            d['ec'] = ecs
            rows.append(d)
        if (gi + 1) % 6 == 0 or gi == len(paths) - 1:
            print(f"[{split_name:7s}] {gi+1:2d}/{len(paths)} graphs done ({time.perf_counter()-t_start:.1f}s)", flush=True)
    return pd.concat(rows, ignore_index=True)

def bootstrap_ci(diff_by_graph, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(diff_by_graph)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff_by_graph[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return diff_by_graph.mean(), lo, hi

def analyze(df, eval_split, cost_type='time', lam=0.005):
    feat_cols = [f'x{i}' for i in range(16)]
    df_p = df[df['W'] >= 0].copy()
    base = df_p[df_p['W'] == 0][['split', 'key', 'regime', 'm', 'k'] + feat_cols].reset_index(drop=True)
    idx = base.set_index(['split', 'key', 'regime', 'm', 'k']).index
    ec_mat = df_p.pivot(index=['split', 'key', 'regime', 'm', 'k'], columns='W', values='ec').reindex(idx)[BUDGETS].to_numpy()
    ms_mat = df_p.pivot(index=['split', 'key', 'regime', 'm', 'k'], columns='W', values='ms').reindex(idx)[BUDGETS].to_numpy()

    cost_mat = (lam * BUDGETS[None, :]) if cost_type == 'world' else (lam * ms_mat)
    util_mat = ec_mat - cost_mat

    tr = (base['split'] == 'train').to_numpy()
    ev = (base['split'] == eval_split).to_numpy()
    X = base[feat_cols].to_numpy()

    probs = np.zeros_like(util_mat)
    for s in range(5):
        net = PolicyNet(16, len(BUDGETS), seed=400 + s)
        net.fit(X[tr], util_mat[tr])
        probs += net.predict_probs(X)
    chosen = probs.argmax(1)

    ev_base = base[ev].copy().reset_index(drop=True)
    ev_ec = ec_mat[ev]
    ev_ms = ms_mat[ev]
    ev_u = util_mat[ev]
    ev_ch = chosen[ev]

    sel_ec = ev_ec[np.arange(len(ev_base)), ev_ch]
    sel_w = BUDGETS[ev_ch]
    sel_ms = ev_ms[np.arange(len(ev_base)), ev_ch]
    sel_u = ev_u[np.arange(len(ev_base)), ev_ch]

    n_g = ev_base['key'].nunique()
    print(f"\n================ PreQ ({cost_type}, lam={lam}) on [{eval_split}] ({n_g} unseen graphs, {len(ev_base)} instances) ================")
    print(f"PreQ selected: EC={sel_ec.mean():.4f}%, W={sel_w.mean():.2f}, ms={sel_ms.mean():.2f}, NetU={sel_u.mean():.4f}")
    for rname, _, _, _ in REGIMES:
        rm = (ev_base['regime'] == rname).to_numpy()
        dist = {int(k): int(v) for k, v in zip(*np.unique(sel_w[rm], return_counts=True))}
        print(f"  [{rname:10s}] PreQ mean W={sel_w[rm].mean():5.1f}  EC={sel_ec[rm].mean():.4f}%  ms={sel_ms[rm].mean():6.2f}  dist={dist}")

    print(f"\nPaired Graph-Level Bootstrap 95% CI (PreQ - Baseline, {n_g} graphs, 10,000 resamples):")
    print(f"{'Baseline':12s} | {'dEC (pp)':>9s} | {'Speedup':>8s} | {'dms':>8s} | {'dNetU [95% CI]':>30s} | {'Win/Loss':>8s}")
    ev_base['sel_u'] = sel_u
    ev_base['sel_ec'] = sel_ec
    for bi, bw in enumerate(BUDGETS):
        ev_base['b_u'] = ev_u[:, bi]
        ev_base['b_ec'] = ev_ec[:, bi]
        g = ev_base.groupby('key')[['sel_u', 'b_u', 'sel_ec', 'b_ec']].mean()
        du = (g['sel_u'] - g['b_u']).to_numpy()
        de = (g['sel_ec'] - g['b_ec']).to_numpy()
        mu, lo, hi = bootstrap_ci(du)
        sig = '*' if lo > 0 else ('x' if hi < 0 else ' ')
        spd = ev_ms[:, bi].mean() / sel_ms.mean()
        print(f"Fixed-{bw:<5d} | {de.mean():+9.4f} | {spd:7.2f}x | {(sel_ms-ev_ms[:,bi]).mean():+8.2f} | {mu:+8.4f} [{lo:+8.4f}, {hi:+8.4f}] {sig} | {int((du>0).sum()):>2d}/{int((du<0).sum()):<2d}")

    for code, label in [(-57, 'CELF-57'), (-112, 'CELF-112'), (-999, 'IM-Greedy')]:
        sub = df[(df['split'] == eval_split) & (df['W'] == code)]
        if len(sub) == 0:
            continue
        sub = sub.set_index(['key', 'regime', 'm', 'k']).reindex(ev_base.set_index(['key', 'regime', 'm', 'k']).index)
        b_ec = sub['ec'].to_numpy()
        b_ms = sub['ms'].to_numpy()
        bw_val = 57.0 if code == -57 else 112.0
        b_cost = (lam * bw_val) if cost_type == 'world' else (lam * b_ms)
        b_u = b_ec - b_cost
        ev_base['b_u'] = b_u
        ev_base['b_ec'] = b_ec
        g = ev_base.groupby('key')[['sel_u', 'b_u', 'sel_ec', 'b_ec']].mean()
        du = (g['sel_u'] - g['b_u']).to_numpy()
        de = (g['sel_ec'] - g['b_ec']).to_numpy()
        mu, lo, hi = bootstrap_ci(du)
        sig = '*' if lo > 0 else ('x' if hi < 0 else ' ')
        spd = b_ms.mean() / sel_ms.mean()
        print(f"{label:12s} | {de.mean():+9.4f} | {spd:7.2f}x | {(sel_ms-b_ms).mean():+8.2f} | {mu:+8.4f} [{lo:+8.4f}, {hi:+8.4f}] {sig} | {int((du>0).sum()):>2d}/{int((du<0).sum()):<2d}")

def main():
    tr_paths = sorted(Path('train/inputs').glob('*.npz'))
    te_paths = sorted(Path('fresh/inputs').glob('*.npz'))
    cf_paths = sorted(Path('confirm/inputs').glob('*.npz'))

    df_tr = collect_split('train',   tr_paths, run_extra=False)
    df_te = collect_split('test',    te_paths, run_extra=True)
    df_cf = collect_split('confirm', cf_paths, run_extra=True)
    df = pd.concat([df_tr, df_te, df_cf], ignore_index=True)
    df.to_csv('bench_realistic19.csv', index=False)

    for sp in ['test', 'confirm']:
        sub = df[df['split'] == sp]
        piv_ec = sub.pivot_table(index='regime', columns='W', values='ec', aggfunc='mean')
        piv_ms = sub.pivot_table(index='regime', columns='W', values='ms', aggfunc='mean')
        order_r = [r[0] for r in REGIMES]
        cols_show = [-999, 0, 16, 32, 64, 112, -57, -112]
        print(f"\n================ [{sp.upper()}] PER-REGIME SUMMARY ================")
        print("Mean EC (%):")
        print(piv_ec.reindex(order_r)[cols_show].rename(columns={-999:'IM-Grd', 0:'ResGrd', -57:'CELF57', -112:'CELF112'}).round(3).to_string())
        print("\nMean End-to-End Time (ms):")
        print(piv_ms.reindex(order_r)[cols_show].rename(columns={-999:'IM-Grd', 0:'ResGrd', -57:'CELF57', -112:'CELF112'}).round(2).to_string())

    analyze(df, 'test',    cost_type='time',  lam=0.005)
    analyze(df, 'confirm', cost_type='time',  lam=0.005)
    analyze(df, 'confirm', cost_type='world', lam=0.005)

if __name__ == '__main__':
    main()
