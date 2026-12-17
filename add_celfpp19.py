import time
import numpy as np
import pandas as pd
from pathlib import Path
from np_core import score, ix, ptr, pre_features, prepare, start
from bench_realistic19 import REGIMES, BUDGETS, PolicyNet, make_regime_graph, bootstrap_ci

def collect_celfpp(split_name, paths):
    rows = []
    t_start = time.perf_counter()
    for gi, p in enumerate(paths):
        key = p.stem
        for rname, ps, xs, skew in REGIMES:
            a = make_regime_graph(p, ps, xs, skew)
            P_mat, _, _ = prepare(a)
            O = []
            meta = []
            for k in [60, 180]:
                o0, _ = start(a, P_mat, k)
                feat = pre_features(a, P_mat, o0, k)
                for cw, code in [(57, -257), (112, -212)]:
                    t0 = time.perf_counter()
                    g, _, _ = a.build(cw, -(99001 + gi * 37))
                    bc = np.empty(k, 'i')
                    ix.onDemandPP(g, k, *ptr(bc))
                    ix.drop(g)
                    tm_c = (time.perf_counter() - t0) * 1000.0
                    O.append(bc)
                    meta.append([split_name, key, rname, a.m, k, code, tm_c] + feat.tolist())
            ecs = 100.0 * np.mean([score(a.evaluate(O, 1000, 106081 + i), 1) for i in range(2)], 0)
            cols = ['split', 'key', 'regime', 'm', 'k', 'W', 'ms'] + [f'x{i}' for i in range(16)]
            d = pd.DataFrame(meta, columns=cols)
            d['ec'] = ecs
            rows.append(d)
        if (gi + 1) % 8 == 0 or gi == len(paths) - 1:
            print(f"[CELF++ {split_name:7s}] {gi+1:2d}/{len(paths)} done ({time.perf_counter()-t_start:.1f}s)", flush=True)
    return pd.concat(rows, ignore_index=True)

def main():
    # Quick exactness sanity check on first confirm graph
    p0 = sorted(Path('confirm/inputs').glob('*.npz'))[0]
    a0 = make_regime_graph(p0, 1.5, 0.35, True)
    g = a0.build(112, -99001)[0]
    b1 = np.empty(60, 'i'); b2 = np.empty(60, 'i')
    t0 = time.perf_counter(); ix.onDemand(g, 60, *ptr(b1)); t1 = (time.perf_counter() - t0)*1000
    t0 = time.perf_counter(); ix.onDemandPP(g, 60, *ptr(b2)); t2 = (time.perf_counter() - t0)*1000
    ix.drop(g)
    ec_check = 100.0 * score(a0.evaluate([b1, b2], 1000, 106081), 1)
    print(f"Sanity check (Urban-Skew, k=60, W=112): CELF={ec_check[0]:.5f}% ({t1:.2f}ms kernel) vs CELF++={ec_check[1]:.5f}% ({t2:.2f}ms kernel) | exact_seed_match={np.array_equal(b1, b2)}")

    df_old = pd.read_csv('bench_realistic19.csv')
    te_paths = sorted(Path('fresh/inputs').glob('*.npz'))
    cf_paths = sorted(Path('confirm/inputs').glob('*.npz'))
    df_te_pp = collect_celfpp('test', te_paths)
    df_cf_pp = collect_celfpp('confirm', cf_paths)
    df = pd.concat([df_old, df_te_pp, df_cf_pp], ignore_index=True)
    df.to_csv('bench_realistic19_full.csv', index=False)

    # Full reporting
    feat_cols = [f'x{i}' for i in range(16)]
    df_p = df[df['W'] >= 0].copy()
    base = df_p[df_p['W'] == 0][['split', 'key', 'regime', 'm', 'k'] + feat_cols].reset_index(drop=True)
    idx = base.set_index(['split', 'key', 'regime', 'm', 'k']).index
    ec_mat = df_p.pivot(index=['split', 'key', 'regime', 'm', 'k'], columns='W', values='ec').reindex(idx)[BUDGETS].to_numpy()
    ms_mat = df_p.pivot(index=['split', 'key', 'regime', 'm', 'k'], columns='W', values='ms').reindex(idx)[BUDGETS].to_numpy()
    tr = (base['split'] == 'train').to_numpy()
    X = base[feat_cols].to_numpy()

    for cost_type, lam in [('time', 0.005), ('world', 0.005)]:
        cost_mat = (lam * BUDGETS[None, :]) if cost_type == 'world' else (lam * ms_mat)
        util_mat = ec_mat - cost_mat
        probs = np.zeros_like(util_mat)
        for s in range(5):
            net = PolicyNet(16, len(BUDGETS), seed=400 + s)
            net.fit(X[tr], util_mat[tr])
            probs += net.predict_probs(X)
        chosen = probs.argmax(1)

        # TrainRule (best fixed W per k on train) & OracleBestFixed (best single fixed W on eval)
        rule_idx = np.zeros(len(base), dtype=int)
        for kv, grp in base[tr].groupby('k'):
            rule_idx[(base['k'] == kv)] = util_mat[grp.index].mean(0).argmax()

        for eval_split in ['confirm', 'test']:
            ev = (base['split'] == eval_split).to_numpy()
            ev_base = base[ev].copy().reset_index(drop=True)
            ev_ec, ev_ms, ev_u, ev_ch = ec_mat[ev], ms_mat[ev], util_mat[ev], chosen[ev]
            sel_ec = ev_ec[np.arange(len(ev_base)), ev_ch]
            sel_w = BUDGETS[ev_ch]
            sel_ms = ev_ms[np.arange(len(ev_base)), ev_ch]
            sel_u = ev_u[np.arange(len(ev_base)), ev_ch]

            n_g = ev_base['key'].nunique()
            print(f"\n================ PreQ-{cost_type.upper()} (lam={lam}) on [{eval_split.upper()}] ({n_g} graphs) ================")
            print(f"PreQ: EC={sel_ec.mean():.4f}%, W={sel_w.mean():.2f}, ms={sel_ms.mean():.2f}, NetU={sel_u.mean():.4f}")
            print(f"{'Baseline':15s} | {'EC(%)':>7s} | {'ms':>7s} | {'dEC(pp)':>8s} | {'Speedup':>7s} | {'dNetU [95% CI]':>29s} | {'Win/Loss':>8s}")

            ev_base['sel_u'] = sel_u; ev_base['sel_ec'] = sel_ec
            # External baselines
            for code, label in [(-999, 'IM-Greedy'), (0, 'ResGreedy'), (-57, 'CELF-57'), (-257, 'CELF++-57'), (-112, 'CELF-112'), (-212, 'CELF++-112')]:
                sub = df[(df['split'] == eval_split) & (df['W'] == code)].set_index(['key', 'regime', 'm', 'k']).reindex(ev_base.set_index(['key', 'regime', 'm', 'k']).index)
                b_ec, b_ms = sub['ec'].to_numpy(), sub['ms'].to_numpy()
                bw_val = {0:0.0, -57:57.0, -257:57.0, -112:112.0, -212:112.0, -999:112.0}[code]
                b_u = b_ec - (lam * bw_val if cost_type == 'world' else lam * b_ms)
                ev_base['b_u'] = b_u; ev_base['b_ec'] = b_ec
                g = ev_base.groupby('key')[['sel_u', 'b_u', 'sel_ec', 'b_ec']].mean()
                du = (g['sel_u'] - g['b_u']).to_numpy(); de = (g['sel_ec'] - g['b_ec']).to_numpy()
                mu, lo, hi = bootstrap_ci(du)
                sig = '*' if lo > 0 else ' '
                print(f"{label:15s} | {b_ec.mean():7.3f} | {b_ms.mean():7.2f} | {de.mean():+8.4f} | {b_ms.mean()/sel_ms.mean():6.2f}x | {mu:+7.4f} [{lo:+7.4f}, {hi:+7.4f}] {sig} | {int((du>0).sum()):>2d}/{int((du<0).sum()):<2d}")

            # Ablations: Fixed-W, TrainRule, OracleBestFixed
            print("-" * 98)
            for bi, bw in enumerate([16, 32, 64, 112], start=1):
                b_ec, b_ms, b_u = ev_ec[:, bi], ev_ms[:, bi], ev_u[:, bi]
                ev_base['b_u'] = b_u; ev_base['b_ec'] = b_ec
                g = ev_base.groupby('key')[['sel_u', 'b_u', 'sel_ec', 'b_ec']].mean()
                du = (g['sel_u'] - g['b_u']).to_numpy(); de = (g['sel_ec'] - g['b_ec']).to_numpy()
                mu, lo, hi = bootstrap_ci(du)
                sig = '*' if lo > 0 else ' '
                print(f"PIICmax(W={bw:<3d})  | {b_ec.mean():7.3f} | {b_ms.mean():7.2f} | {de.mean():+8.4f} | {b_ms.mean()/sel_ms.mean():6.2f}x | {mu:+7.4f} [{lo:+7.4f}, {hi:+7.4f}] {sig} | {int((du>0).sum()):>2d}/{int((du<0).sum()):<2d}")

            for label, r_arr in [('TrainRule', rule_idx[ev]), ('OracleBestFixed', np.full(len(ev_base), ev_u.mean(0).argmax()))]:
                b_ec = ev_ec[np.arange(len(ev_base)), r_arr]
                b_ms = ev_ms[np.arange(len(ev_base)), r_arr]
                b_u  = ev_u[np.arange(len(ev_base)), r_arr]
                ev_base['b_u'] = b_u; ev_base['b_ec'] = b_ec
                g = ev_base.groupby('key')[['sel_u', 'b_u', 'sel_ec', 'b_ec']].mean()
                du = (g['sel_u'] - g['b_u']).to_numpy(); de = (g['sel_ec'] - g['b_ec']).to_numpy()
                mu, lo, hi = bootstrap_ci(du)
                sig = '*' if lo > 0 else ' '
                print(f"{label:15s} | {b_ec.mean():7.3f} | {b_ms.mean():7.2f} | {de.mean():+8.4f} | {b_ms.mean()/sel_ms.mean():6.2f}x | {mu:+7.4f} [{lo:+7.4f}, {hi:+7.4f}] {sig} | {int((du>0).sum()):>2d}/{int((du<0).sum()):<2d}")

if __name__ == '__main__':
    main()
