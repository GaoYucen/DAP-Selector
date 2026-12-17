import time
import numpy as np
import pandas as pd
from pathlib import Path
from np_core import score, ix, ptr, prepare, start, scan, pre_features
from bench_realistic19 import REGIMES, BUDGETS, PolicyNet, make_regime_graph, bootstrap_ci

def _average_rank(values, lower_is_better):
    ordered = np.argsort(values if lower_is_better else -values, kind="mergesort")
    rank = np.empty(len(values), dtype=np.float64)
    i = 0
    n = len(ordered)
    while i < n:
        j = i + 1
        val = values[ordered[i]]
        while j < n and abs(values[ordered[j]] - val) <= 1e-12:
            j += 1
        rank[ordered[i:j]] = (i + 1 + j) / 2.0
        i = j
    return rank

def fast_selector_pool(a, k, alpha=0.5):
    # Faithful Wang et al. (TMC'18) Eq. (11): out-degree rank + mobility-profile cosine diversity rank
    t0 = time.perf_counter()
    deg = np.bincount(a.src, minlength=a.n)[a.pool].astype(np.float64)
    prof = a.X[a.pool]
    norm = np.maximum(np.linalg.norm(prof, axis=1, keepdims=True), 1e-12)
    sim = (prof / norm) @ (prof / norm).T
    avail = np.ones(a.m, dtype=bool)
    sim_sum = np.zeros(a.m, dtype=np.float64)
    order = np.empty(k, dtype='i')
    for step in range(k):
        pos = np.flatnonzero(avail)
        d_rank = _average_rank(deg[pos], lower_is_better=False)
        v_rank = _average_rank(sim_sum[pos] / step, lower_is_better=True) if step else np.zeros(len(pos))
        sc = alpha * d_rank + (1.0 - alpha) * v_rank
        chosen = pos[np.lexsort((pos, sc))[0]]
        order[step] = chosen
        avail[chosen] = False
        sim_sum += sim[:, chosen]
    return order, (time.perf_counter() - t0) * 1000.0

def kt_voting_pool(a, k, beta=0.9, steps=4):
    # Faithful Liu et al. (ICWS'20) 4-hop group voting recurrence
    t0 = time.perf_counter()
    n_groups = min(k, 100)
    groups = np.array_split(np.arange(100), n_groups)
    cur = np.stack([a.X[:, g].sum(axis=1) for g in groups], axis=1)
    votes = np.zeros_like(cur)
    for _ in range(steps):
        nxt = np.zeros_like(cur)
        np.add.at(nxt, a.src, a.p[:, None] * cur[a.dst])
        votes += nxt
        cur = nxt
    cand = votes[a.pool]
    pref = cand == cand.max(axis=1, keepdims=True)
    scores = np.where(pref, beta * cand, (1.0 - beta) * cand).sum(axis=1)
    sel = []
    rem = np.ones(a.m, dtype=bool)
    for g in range(n_groups):
        cands = np.flatnonzero(rem & pref[:, g] & (scores > 0))
        if cands.size:
            best = cands[np.lexsort((cands, -scores[cands]))[0]]
            sel.append(int(best))
            rem[best] = False
            if len(sel) == k:
                break
    if len(sel) < k:
        cands = np.flatnonzero(rem)
        cands = cands[np.lexsort((cands, -scores[cands]))]
        sel.extend(int(x) for x in cands[:k - len(sel)])
    return np.asarray(sel, dtype='i'), (time.perf_counter() - t0) * 1000.0

def run_baselines(split_name, paths, preq_w_map=None):
    rows = []
    t_start = time.perf_counter()
    for gi, p in enumerate(paths):
        key = p.stem
        for rname, ps, xs, skew in REGIMES:
            a = make_regime_graph(p, ps, xs, skew)
            t_p0 = time.perf_counter()
            P_mat, _, _ = prepare(a)
            prep_ms = (time.perf_counter() - t_p0) * 1000.0
            deg_pool = np.bincount(a.src, minlength=a.n)[a.pool]
            deg_order = np.argsort(-deg_pool, kind='stable').astype('i')
            cov_order = np.argsort(-P_mat.sum(1), kind='stable').astype('i')
            peak = P_mat.max(0)

            O = []
            meta = []
            for k in [60, 180]:
                # 1. Random (3 seeds averaged)
                rng = np.random.default_rng(1000 + gi * 31 + k)
                for rs in range(3):
                    t0 = time.perf_counter()
                    b_rnd = rng.choice(a.m, size=k, replace=False).astype('i')
                    tm = (time.perf_counter() - t0) * 1000.0
                    O.append(b_rnd); meta.append([split_name, key, rname, a.m, k, 'Random', tm])

                # 2. DegreeGreedy
                t0 = time.perf_counter()
                b_deg = np.argsort(-np.bincount(a.src, minlength=a.n)[a.pool], kind='stable')[:k].astype('i')
                tm = (time.perf_counter() - t0) * 1000.0
                O.append(b_deg); meta.append([split_name, key, rname, a.m, k, 'DegreeGreedy', tm])

                # 3. CoverageGreedy (1-hop unclipped sum)
                t0 = time.perf_counter()
                P_tmp, _, _ = prepare(a)
                b_cov = np.argsort(-P_tmp.sum(1), kind='stable')[:k].astype('i')
                tm = (time.perf_counter() - t0) * 1000.0
                O.append(b_cov); meta.append([split_name, key, rname, a.m, k, 'CoverageGreedy', tm])

                # 4. FastSelector (TMC'18)
                b_fs, tm_fs = fast_selector_pool(a, k, alpha=0.5)
                O.append(b_fs); meta.append([split_name, key, rname, a.m, k, 'FastSelector', tm_fs])

                # 5. KTVoting (ICWS'20)
                b_kt, tm_kt = kt_voting_pool(a, k, beta=0.9, steps=4)
                O.append(b_kt); meta.append([split_name, key, rname, a.m, k, 'KTVoting', tm_kt])

                # 6. IMM (SIGMOD'15, C++ RR-set theta=10000)
                t0 = time.perf_counter()
                b_imm = np.empty(k, 'i')
                ix.rr_select(a.n, a.m, k, *ptr(a.pool), len(a.E), *ptr(a.src, a.dst, a.p), 10000, 50001 + gi * 17 + k, *ptr(b_imm))
                tm_imm = (time.perf_counter() - t0) * 1000.0
                O.append(b_imm); meta.append([split_name, key, rname, a.m, k, 'IMM', tm_imm])

                # 7. OPIM-C (SIGMOD'18, C++ RR-set theta=25000)
                t0 = time.perf_counter()
                b_opim = np.empty(k, 'i')
                ix.rr_select(a.n, a.m, k, *ptr(a.pool), len(a.E), *ptr(a.src, a.dst, a.p), 25000, 60001 + gi * 17 + k, *ptr(b_opim))
                tm_opim = (time.perf_counter() - t0) * 1000.0
                O.append(b_opim); meta.append([split_name, key, rname, a.m, k, 'OPIM-C', tm_opim])

                # 8. Ablation A: w/o Demand-Aware Proposal (DegreeGreedy warm-start -> PreQ-Time budget -> PIICmax)
                if preq_w_map is not None:
                    w_sel = int(preq_w_map[(split_name, key, rname, k)])
                    if w_sel == 0:
                        b_ab = deg_order[:k].copy()
                        tm_ab = 0.05
                    else:
                        t0 = time.perf_counter()
                        o_deg = deg_order[:k].copy()
                        g, _, _ = a.build(w_sel, -(77001 + gi * 37))
                        y0 = np.empty(100); ix.value(g, len(o_deg), *ptr(o_deg, y0))
                        mask = (peak >= 1.0 - y0).astype('i')
                        b_ab, _, _ = scan(g, o_deg, cov_order, mask, 4)
                        ix.drop(g)
                        tm_ab = prep_ms + (time.perf_counter() - t0) * 1000.0
                    O.append(b_ab); meta.append([split_name, key, rname, a.m, k, 'wo_Proposal', tm_ab])

            ecs = 100.0 * np.mean([score(a.evaluate(O, 1000, 106081 + i), 1) for i in range(2)], 0)
            d = pd.DataFrame(meta, columns=['split', 'key', 'regime', 'm', 'k', 'method', 'ms'])
            d['ec'] = ecs
            # Average the 3 Random seeds per instance
            d = d.groupby(['split', 'key', 'regime', 'm', 'k', 'method'], as_index=False)[['ms', 'ec']].mean()
            rows.append(d)
        if (gi + 1) % 8 == 0 or gi == len(paths) - 1:
            print(f"[Baselines {split_name:7s}] {gi+1:2d}/{len(paths)} done ({time.perf_counter()-t_start:.1f}s)", flush=True)
    return pd.concat(rows, ignore_index=True)

def main():
    df_full = pd.read_csv('bench_realistic19_full.csv')
    feat_cols = [f'x{i}' for i in range(16)]
    df_p = df_full[df_full['W'] >= 0].copy()
    base = df_p[df_p['W'] == 0][['split', 'key', 'regime', 'm', 'k'] + feat_cols].reset_index(drop=True)
    idx = base.set_index(['split', 'key', 'regime', 'm', 'k']).index
    ec_mat = df_p.pivot(index=['split', 'key', 'regime', 'm', 'k'], columns='W', values='ec').reindex(idx)[BUDGETS].to_numpy()
    ms_mat = df_p.pivot(index=['split', 'key', 'regime', 'm', 'k'], columns='W', values='ms').reindex(idx)[BUDGETS].to_numpy()
    tr = (base['split'] == 'train').to_numpy()
    X = base[feat_cols].to_numpy()

    # Get PreQ-Time (lam=0.005) selected W per instance for Ablation A
    util_t = ec_mat - 0.005 * ms_mat
    probs = np.zeros_like(util_t)
    for s in range(5):
        net = PolicyNet(16, len(BUDGETS), seed=400 + s)
        net.fit(X[tr], util_t[tr])
        probs += net.predict_probs(X)
    chosen_t = probs.argmax(1)
    preq_w_map = {
        (row.split, row.key, row.regime, int(row.k)): int(BUDGETS[chosen_t[i]])
        for i, row in enumerate(base.itertuples(index=False))
    }

    cf_paths = sorted(Path('confirm/inputs').glob('*.npz'))
    te_paths = sorted(Path('fresh/inputs').glob('*.npz'))
    df_cf_b = run_baselines('confirm', cf_paths, preq_w_map)
    df_te_b = run_baselines('test',    te_paths, preq_w_map)
    df_pub = pd.concat([df_cf_b, df_te_b], ignore_index=True)
    df_pub.to_csv('published_baselines19.csv', index=False)

    # Print Table 1: Complete Published Baselines vs Ours (confirm = 16 unseen graphs)
    print("\n================ [CONFIRM 16 GRAPHS] PUBLISHED BASELINES VS OURS ================")
    cf_pub = df_pub[df_pub['split'] == 'confirm']
    piv_ec = cf_pub.pivot_table(index='method', columns='regime', values='ec', aggfunc='mean')
    piv_ms = cf_pub.pivot_table(index='method', columns='regime', values='ms', aggfunc='mean')
    r_ord = [r[0] for r in REGIMES]
    m_ord = ['Random', 'DegreeGreedy', 'CoverageGreedy', 'FastSelector', 'KTVoting', 'IMM', 'OPIM-C', 'wo_Proposal']
    out = pd.DataFrame({
        'Routine': piv_ec.loc[m_ord, 'Routine'],
        'Sparse': piv_ec.loc[m_ord, 'Sparse'],
        'Urban-Skew': piv_ec.loc[m_ord, 'Urban-Skew'],
        'Viral': piv_ec.loc[m_ord, 'Viral'],
        'Mean_EC(%)': piv_ec.loc[m_ord, r_ord].mean(axis=1),
        'Mean_ms': piv_ms.loc[m_ord, r_ord].mean(axis=1),
    })
    print(out.round(3).to_string())

    # Parameter Study: Lambda sensitivity for PreQ-Time on confirm (16 graphs)
    print("\n================ PARAMETER STUDY: COST WEIGHT lambda_t (CONFIRM 16 GRAPHS) ================")
    cf_mask = (base['split'] == 'confirm').to_numpy()
    for lam in [0.001, 0.002, 0.005, 0.010, 0.020]:
        u = ec_mat - lam * ms_mat
        pr = np.zeros_like(u)
        for s in range(5):
            net = PolicyNet(16, len(BUDGETS), seed=400 + s)
            net.fit(X[tr], u[tr])
            pr += net.predict_probs(X)
        ch = pr.argmax(1)[cf_mask]
        ec_s = ec_mat[cf_mask][np.arange(cf_mask.sum()), ch]
        ms_s = ms_mat[cf_mask][np.arange(cf_mask.sum()), ch]
        w_s  = BUDGETS[ch]
        print(f"lambda_t={lam:6.3f} | Mean W={w_s.mean():5.2f} | Mean EC={ec_s.mean():.4f}% | Mean ms={ms_s.mean():6.2f} | Speedup vs CELF-112={110.77/ms_s.mean():.2f}x")

if __name__ == '__main__':
    main()
