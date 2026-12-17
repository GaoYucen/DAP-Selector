import time
import numpy as np
import pandas as pd
from pathlib import Path
from np_core import Graph, prepare, start, scan, score, ix, ptr, pre_features
from bench_realistic19 import REGIMES, BUDGETS, PolicyNet, make_regime_graph
from run_recent_baselines19 import train_piano, select_piano
from run_dqnselector19 import train_dqn, select_dqn

def train_preq_ensemble(df_full, lam=0.005):
    feat_cols = [f'x{i}' for i in range(16)]
    df_p = df_full[df_full['W'] >= 0].copy()
    base = df_p[df_p['W'] == 0][['split', 'key', 'regime', 'm', 'k'] + feat_cols].reset_index(drop=True)
    idx = base.set_index(['split', 'key', 'regime', 'm', 'k']).index
    ec_mat = df_p.pivot(index=['split', 'key', 'regime', 'm', 'k'], columns='W', values='ec').reindex(idx)[BUDGETS].to_numpy()
    ms_mat = df_p.pivot(index=['split', 'key', 'regime', 'm', 'k'], columns='W', values='ms').reindex(idx)[BUDGETS].to_numpy()
    util_mat = ec_mat - lam * ms_mat
    tr = (base['split'] == 'train').to_numpy()
    X = base[feat_cols].to_numpy()
    nets = []
    for s in range(5):
        net = PolicyNet(16, len(BUDGETS), seed=400 + s)
        net.fit(X[tr], util_mat[tr])
        nets.append(net)
    return nets

def route_w(nets, feat):
    x = feat[None, :]
    probs = sum(net.predict_probs(x) for net in nets)
    return int(BUDGETS[int(probs.argmax(1)[0])])

def run_dap_timed(a, k, gi, nets):
    t0 = time.perf_counter()
    P_mat, _, _ = prepare(a)
    pi = np.argsort(-P_mat.sum(1), kind='stable').astype('i')
    peak = P_mat.max(0)
    o0, _ = start(a, P_mat, k)
    feat = pre_features(a, P_mat, o0, k)
    w_star = route_w(nets, feat)
    prep_prop_ms = (time.perf_counter() - t0) * 1000.0

    if w_star == 0:
        return o0, w_star, prep_prop_ms, 0.0, 0.0

    t1 = time.perf_counter()
    g, _, _ = a.build(w_star, -(77001 + gi * 37))
    build_ms = (time.perf_counter() - t1) * 1000.0

    t2 = time.perf_counter()
    y0 = np.empty(100)
    ix.value(g, len(o0), *ptr(o0, y0))
    mask = (peak >= 1.0 - y0).astype('i')
    b, _, _ = scan(g, o0, pi, mask, 4)
    ix.drop(g)
    scan_ms = (time.perf_counter() - t2) * 1000.0
    return b, w_star, prep_prop_ms, build_ms, scan_ms

def run_celfpp_timed(a, k, gi, cw=112):
    t0 = time.perf_counter()
    g, _, _ = a.build(cw, -(99001 + gi * 37))
    build_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    bc = np.empty(k, 'i')
    ix.onDemandPP(g, k, *ptr(bc))
    ix.drop(g)
    queue_ms = (time.perf_counter() - t1) * 1000.0
    return bc, build_ms, queue_ms

def make_churned_graph(a_base, drop_rate, seed):
    """Return a copy of Graph a_base with nested edge deletion at rate drop_rate."""
    if drop_rate <= 0.0:
        return a_base
    rng = np.random.default_rng(seed)
    u = rng.random(len(a_base.E))
    keep = u >= drop_rate
    # Clone lightweight object
    g = object.__new__(Graph)
    g.pool = a_base.pool
    g.X = a_base.X
    g.E = np.ascontiguousarray(a_base.E[keep], dtype='d')
    g.src = np.ascontiguousarray(g.E[:, 0], dtype='i')
    g.dst = np.ascontiguousarray(g.E[:, 1], dtype='i')
    g.p = np.ascontiguousarray(g.E[:, 2], dtype='d')
    g.n = a_base.n
    g.m = a_base.m
    g.args = a_base.args
    g.e = (len(g.E), *ptr(g.src, g.dst, g.p, g.X))
    return g

def eval_per_region(a, orders):
    """Return (len(orders), 100) per-region capped fulfillment in [0, 1] over 2,000 common worlds."""
    y_mean = 0.5 * (a.evaluate(orders, 1000, 106081) + a.evaluate(orders, 1000, 106082))
    return np.minimum(1.0, y_mean)

def main():
    t_all = time.perf_counter()
    df_full = pd.read_csv('bench_realistic19_full.csv')
    tr_paths = sorted(Path('train/inputs').glob('*.npz'))
    cf_paths = sorted(Path('confirm/inputs').glob('*.npz'))

    print("1) Training frozen PreQ ensemble, PIANO, and DQNSelector on train split...", flush=True)
    nets = train_preq_ensemble(df_full, lam=0.005)
    piano_model = train_piano(tr_paths)
    dqn_net = train_dqn(tr_paths)

    # ------------------------------------------------------------------
    # Diagnostic A: Per-regime Latency Component Breakdown (16 confirm graphs)
    # ------------------------------------------------------------------
    print("2) Measuring per-regime latency breakdown (DAP-Selector vs CELF++)...", flush=True)
    lat_rows = []
    for gi, p in enumerate(cf_paths):
        key = p.stem
        for rname, ps, xs, skew in REGIMES:
            a = make_regime_graph(p, ps, xs, skew)
            for k in [60, 180]:
                _, w_star, prep_ms, build_ms, scan_ms = run_dap_timed(a, k, gi, nets)
                _, c_build_ms, c_queue_ms = run_celfpp_timed(a, k, gi, cw=112)
                lat_rows.append([key, rname, k, w_star, prep_ms, build_ms, scan_ms,
                                 prep_ms + build_ms + scan_ms, c_build_ms, c_queue_ms,
                                 c_build_ms + c_queue_ms])
    df_lat = pd.DataFrame(lat_rows, columns=[
        'key', 'regime', 'k', 'W_star', 'dap_prep_ms', 'dap_build_ms', 'dap_scan_ms',
        'dap_total_ms', 'celf_build_ms', 'celf_queue_ms', 'celf_total_ms'
    ])
    df_lat.to_csv('tmc_latency_breakdown19.csv', index=False)
    print("\n=== PER-REGIME LATENCY BREAKDOWN (ms, 16 confirm graphs) ===")
    print(df_lat.groupby('regime')[['W_star', 'dap_prep_ms', 'dap_build_ms', 'dap_scan_ms',
                                    'dap_total_ms', 'celf_build_ms', 'celf_queue_ms', 'celf_total_ms']].mean().reindex([r[0] for r in REGIMES]).round(2).to_string())

    # ------------------------------------------------------------------
    # Diagnostic B: Urban-Skew 10x10 Spatial Fulfillment (16 confirm graphs, k=180)
    # ------------------------------------------------------------------
    print("\n3) Computing Urban-Skew 10x10 spatial fulfillment (k=180, 16 confirm graphs)...", flush=True)
    methods_sp = ['PIANO', 'OneRound-BwA', 'DQNSelector', 'DAP-Selector', 'CELF++']
    reg_fulfill = {m: [] for m in methods_sp}
    sp_rows = []
    for gi, p in enumerate(cf_paths):
        key = p.stem
        a = make_regime_graph(p, 1.50, 0.35, True)  # Urban-Skew
        k = 180
        b_pi, _ = select_piano(a, k, piano_model)
        b_or = np.empty(k, 'i')
        ix.oneround_bwa(a.n, a.m, k, *ptr(a.pool), len(a.E), *ptr(a.src, a.dst, a.p), 15000, 20, 70001 + gi * 19 + k, *ptr(b_or))
        b_dqn, _ = select_dqn(a, k, dqn_net)
        b_dap, _, _, _, _ = run_dap_timed(a, k, gi, nets)
        b_celf, _, _ = run_celfpp_timed(a, k, gi, cw=112)

        f_mat = eval_per_region(a, [b_pi, b_or, b_dqn, b_dap, b_celf])  # (5, 100)
        for mi, mname in enumerate(methods_sp):
            vec = f_mat[mi]
            reg_fulfill[mname].append(vec)
            hot_ec = 100.0 * vec[:20].mean()
            sub_ec = 100.0 * vec[20:].mean()
            all_ec = 100.0 * vec.mean()
            hot_sat = 100.0 * (vec[:20] >= 0.999).mean()
            hot_low = 100.0 * (vec[:20] < 0.25).mean()
            sp_rows.append([key, mname, all_ec, hot_ec, sub_ec, hot_sat, hot_low])

    df_sp = pd.DataFrame(sp_rows, columns=['key', 'method', 'overall_ec', 'hotspot_ec', 'suburb_ec', 'hotspot_full_pct', 'hotspot_severe_under_pct'])
    df_sp.to_csv('tmc_spatial_summary19.csv', index=False)
    np.savez(
        'tmc_spatial_fulfillment19.npz',
        keys=np.array([p.stem for p in cf_paths]),
        **{m.replace('-', '_').replace('+', 'p'): np.array(reg_fulfill[m]) for m in methods_sp}
    )
    print("\n=== URBAN-SKEW SPATIAL FULFILLMENT SUMMARY (k=180, 16 confirm graphs) ===")
    print(df_sp.groupby('method')[['overall_ec', 'hotspot_ec', 'suburb_ec', 'hotspot_full_pct', 'hotspot_severe_under_pct']].mean().reindex(methods_sp).round(2).to_string())

    # ------------------------------------------------------------------
    # Diagnostic C: Dynamic Mobile Social-Link Churn (0%, 5%, 10%, 20%)
    # ------------------------------------------------------------------
    print("\n4) Running Dynamic Mobile Social-Link Churn (Urban-Skew, k=180, 16 confirm graphs)...", flush=True)
    churn_rates = [0.00, 0.05, 0.10, 0.20]
    ch_rows = []
    for gi, p in enumerate(cf_paths):
        key = p.stem
        a0 = make_regime_graph(p, 1.50, 0.35, True)  # Urban-Skew
        k = 180
        # Pre-compute stale seeds on unperturbed graph G_0
        b_dap_stale, _, _, _, _ = run_dap_timed(a0, k, gi, nets)
        for rho in churn_rates:
            ag = make_churned_graph(a0, rho, seed=55001 + gi * 97)
            b_dap, w_s, pr_m, bd_m, sc_m = run_dap_timed(ag, k, gi, nets)
            t_dap = pr_m + bd_m + sc_m

            b_celf, cb_m, cq_m = run_celfpp_timed(ag, k, gi, cw=112)
            t_celf = cb_m + cq_m

            b_dqn, t_dqn = select_dqn(ag, k, dqn_net)

            t0 = time.perf_counter()
            b_or = np.empty(k, 'i')
            ix.oneround_bwa(ag.n, ag.m, k, *ptr(ag.pool), len(ag.E), *ptr(ag.src, ag.dst, ag.p), 15000, 20, 70001 + gi * 19 + k, *ptr(b_or))
            t_or = (time.perf_counter() - t0) * 1000.0

            f_mat = eval_per_region(ag, [b_dap, b_dap_stale, b_celf, b_dqn, b_or])
            ecs = 100.0 * f_mat.mean(axis=1)
            hots = 100.0 * f_mat[:, :20].mean(axis=1)
            for mname, ec_v, hot_v, tm_v in [
                ('DAP-Selector', ecs[0], hots[0], t_dap),
                ('DAP-Stale',    ecs[1], hots[1], 0.0),
                ('CELF++',       ecs[2], hots[2], t_celf),
                ('DQNSelector',  ecs[3], hots[3], t_dqn),
                ('OneRound-BwA', ecs[4], hots[4], t_or),
            ]:
                ch_rows.append([key, int(round(rho * 100)), mname, ec_v, hot_v, tm_v])

    df_ch = pd.DataFrame(ch_rows, columns=['key', 'churn_pct', 'method', 'ec', 'hotspot_ec', 'ms'])
    df_ch.to_csv('tmc_churn_robustness19.csv', index=False)
    print("\n=== DYNAMIC MOBILE SOCIAL-LINK CHURN (Urban-Skew, k=180, 16 confirm graphs) ===")
    piv_ec = df_ch.pivot_table(index='method', columns='churn_pct', values='ec', aggfunc='mean')
    piv_ms = df_ch.pivot_table(index='method', columns='churn_pct', values='ms', aggfunc='mean')
    m_ord = ['DAP-Selector', 'CELF++', 'DAP-Stale', 'DQNSelector', 'OneRound-BwA']
    print("Mean EC (%):")
    print(piv_ec.reindex(m_ord).round(3).to_string())
    print("\nMean Re-Dispatch Latency (ms):")
    print(piv_ms.reindex(m_ord).round(2).to_string())
    print(f"\nAll TMC diagnostics finished in {time.perf_counter()-t_all:.1f}s.", flush=True)

if __name__ == '__main__':
    main()
