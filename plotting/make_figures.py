import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench_realistic19 import REGIMES, BUDGETS, PolicyNet

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 8.3,
    'axes.labelsize': 8.5,
    'axes.titlesize': 8.8,
    'legend.fontsize': 7.2,
    'xtick.labelsize': 7.7,
    'ytick.labelsize': 7.7,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

REPO_ROOT = Path(__file__).resolve().parent.parent
ROOT = REPO_ROOT / 'results'
FIG_DIR = REPO_ROOT / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Cohesive IEEE TMC Palette
C_BLUE   = '#1C5491'
C_RED    = '#C44E52'
C_ORANGE = '#C55A11'
C_GREEN  = '#00876C'
C_PURPLE = '#7A68A6'
C_DARK   = '#262626'
C_GRAY   = '#666666'

df_full = pd.read_csv(ROOT / 'bench_realistic19_full.csv')
df_pub  = pd.read_csv(ROOT / 'published_baselines19.csv')
df_rec  = pd.read_csv(ROOT / 'recent_baselines19.csv')
df_dqn  = pd.read_csv(ROOT / 'dqnselector_sigir24.csv')
df_lat  = pd.read_csv(ROOT / 'tmc_latency_breakdown19.csv')
df_ch   = pd.read_csv(ROOT / 'tmc_churn_robustness19.csv')
sp_npz  = np.load(ROOT / 'tmc_spatial_fulfillment19.npz')

feat_cols = [f'x{i}' for i in range(16)]
df_p = df_full[df_full['W'] >= 0].copy()
base = df_p[df_p['W'] == 0][['split', 'key', 'regime', 'm', 'k'] + feat_cols].reset_index(drop=True)
idx = base.set_index(['split', 'key', 'regime', 'm', 'k']).index
ec_mat = df_p.pivot(index=['split', 'key', 'regime', 'm', 'k'], columns='W', values='ec').reindex(idx)[BUDGETS].to_numpy()
ms_mat = df_p.pivot(index=['split', 'key', 'regime', 'm', 'k'], columns='W', values='ms').reindex(idx)[BUDGETS].to_numpy()
tr = (base['split'] == 'train').to_numpy()
X = base[feat_cols].to_numpy()

lam_sweep = [0.001, 0.002, 0.005, 0.010, 0.020]
preq_curves = {'test': [], 'confirm': []}
chosen_default = None
for lam in lam_sweep:
    u = ec_mat - lam * ms_mat
    pr = np.zeros_like(u)
    for s in range(5):
        net = PolicyNet(16, len(BUDGETS), seed=400 + s)
        net.fit(X[tr], u[tr])
        pr += net.predict_probs(X)
    ch = pr.argmax(1)
    if lam == 0.005:
        chosen_default = ch.copy()
    for sp in ['test', 'confirm']:
        m_sp = (base['split'] == sp).to_numpy()
        ec_s = ec_mat[m_sp][np.arange(m_sp.sum()), ch[m_sp]].mean()
        ms_s = ms_mat[m_sp][np.arange(m_sp.sum()), ch[m_sp]].mean()
        preq_curves[sp].append((lam, ms_s, ec_s))

# PreQ-World (hardware-agnostic world cost)
u_w = ec_mat - 0.005 * BUDGETS[None, :]
pr_w = np.zeros_like(u_w)
for s in range(5):
    net = PolicyNet(16, len(BUDGETS), seed=400 + s)
    net.fit(X[tr], u_w[tr])
    pr_w += net.predict_probs(X)
ch_world = pr_w.argmax(1)

# ==============================================================================
# Figure 3: Upgraded High-Info EC vs Runtime Pareto Trade-off (2 Panels)
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.55), sharey=False)
for ax, sp, title in zip(
    axes,
    ['test', 'confirm'],
    ['(a) Primary Test Split (24 Unseen Graphs, 192 Tasks)', '(b) Confirmation Split (16 Unseen Graphs, 128 Tasks)']
):
    m_sp = (base['split'] == sp).to_numpy()
    celfpp = df_full[(df_full['split'] == sp) & (df_full['W'] == -212)]
    celf_ms, celf_ec = celfpp['ms'].mean(), celfpp['ec'].mean()

    # Shaded Pareto-dominance region over CELF++
    ax.axhspan(celf_ec, 54.0, xmin=0.0, xmax=celf_ms / 126.0, color='#EBF4EE', alpha=0.65, zorder=0)
    ax.axhline(celf_ec, color=C_DARK, linestyle=':', lw=0.75, alpha=0.65, zorder=1)

    # Fixed-W frontier
    fw_ms = [ms_mat[m_sp, i].mean() for i in range(1, 5)]
    fw_ec = [ec_mat[m_sp, i].mean() for i in range(1, 5)]
    ax.plot(fw_ms, fw_ec, 'o--', color='#4C72B0', lw=1.2, ms=4.0, label='PIICmax Fixed-$W$', zorder=3)
    for wv, x_v, y_v, dx, dy in zip([16, 32, 64, 112], fw_ms, fw_ec, [-6, -1, 0, 14], [-11, -12, -11, 2]):
        ax.annotate(f'$W$={wv}', (x_v, y_v), xytext=(dx, dy), textcoords='offset points',
                    ha='center', fontsize=6.8, color='#2F4F7F')

    # DAP-Selector lambda_t sweep + default star
    p_ms = [x[1] for x in preq_curves[sp]]
    p_ec = [x[2] for x in preq_curves[sp]]
    ax.plot(p_ms, p_ec, '-', color=C_RED, lw=1.6, alpha=0.9, zorder=4)
    ax.scatter(p_ms, p_ec, color=C_RED, s=16, zorder=5)
    ax.scatter([p_ms[2]], [p_ec[2]], marker='*', s=145, color=C_RED, edgecolor='black', lw=0.6,
               label='DAP-Selector (ours)', zorder=8)

    # PreQ-World marker
    pw_ec = ec_mat[m_sp][np.arange(m_sp.sum()), ch_world[m_sp]].mean()
    pw_ms = ms_mat[m_sp][np.arange(m_sp.sum()), ch_world[m_sp]].mean()
    ax.scatter([pw_ms], [pw_ec], marker='P', s=42, color=C_BLUE, edgecolor='white', lw=0.5,
               label='PreQ-World ($\\lambda_w$)', zorder=7)

    # Speedup horizontal bracket from DAP-Selector to CELF++
    y_br = celf_ec + (0.62 if sp == 'test' else 0.72)
    ax.annotate('', xy=(p_ms[2], y_br), xytext=(celf_ms, y_br),
                arrowprops=dict(arrowstyle='<->', color=C_RED, lw=1.0))
    spd_lbl = '4.11$\\times$ faster' if sp == 'test' else '3.42$\\times$ faster'
    ax.text(0.5 * (p_ms[2] + celf_ms), y_br + 0.14, f'DAP-Selector: {spd_lbl}',
            ha='center', va='bottom', fontsize=7.0, fontweight='bold', color='#A62B2E')

    # CELF++
    ax.scatter([celf_ms], [celf_ec], marker='s', s=40, color=C_DARK, label='CELF++ ($W$=112)', zorder=6)
    ax.annotate('CELF++', (celf_ms, celf_ec), xytext=(-4, -12), textcoords='offset points',
                ha='right', fontsize=7.0, color=C_DARK, fontweight='bold')

    # DQNSelector
    dqn = df_dqn[df_dqn['split'] == sp]
    ax.scatter([dqn['ms'].mean()], [dqn['ec'].mean()], marker='D', s=34, color=C_ORANGE,
               label="DQNSelector (SIGIR'24)", zorder=6)
    ax.annotate("DQNSelector\n(SIGIR'24)", (dqn['ms'].mean(), dqn['ec'].mean()),
                xytext=(6, -6), textcoords='offset points', fontsize=6.7, color=C_ORANGE)

    # FastSelector, PIANO, CoverageGreedy
    fs = df_pub[(df_pub['split'] == sp) & (df_pub['method'] == 'FastSelector')]
    pi = df_rec[(df_rec['split'] == sp) & (df_rec['method'] == 'PIANO')]
    cg = df_pub[(df_pub['split'] == sp) & (df_pub['method'] == 'CoverageGreedy')]
    ax.scatter([fs['ms'].mean()], [fs['ec'].mean()], marker='^', s=36, color=C_GREEN,
               label="FastSelector (TMC'19)", zorder=5)
    ax.scatter([pi['ms'].mean()], [pi['ec'].mean()], marker='v', s=36, color=C_PURPLE,
               label="PIANO (TCSS'23)", zorder=5)
    ax.scatter([cg['ms'].mean()], [cg['ec'].mean()], marker='X', s=34, color=C_GRAY,
               label='CoverageGreedy', zorder=5)
    ax.annotate('FastSelector', (fs['ms'].mean(), fs['ec'].mean()),
                xytext=(5, 1), textcoords='offset points', fontsize=6.7, color=C_GREEN)
    ax.annotate('PIANO', (pi['ms'].mean(), pi['ec'].mean()),
                xytext=(5, -3), textcoords='offset points', fontsize=6.7, color=C_PURPLE)
    ax.annotate('CovGreedy', (cg['ms'].mean(), cg['ec'].mean()),
                xytext=(5, -3), textcoords='offset points', fontsize=6.6, color=C_GRAY)

    ax.set_title(title, pad=4, fontweight='bold')
    ax.set_xlabel('Mean End-to-End Runtime (ms)')
    ax.set_ylabel('Mean Expected Coverage (%)')
    ax.grid(True, linestyle=':', alpha=0.45)
    ax.set_xlim(-2, 126)
    if sp == 'test':
        ax.set_ylim(45.2, 53.0)
    else:
        ax.set_ylim(41.8, 50.6)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.05), columnspacing=1.0)
plt.tight_layout(rect=[0, 0.11, 1, 1])
fig.savefig(FIG_DIR / 'pareto_tradeoff.pdf', bbox_inches='tight')
plt.close(fig)

# ==============================================================================
# Figure 4: 3-Panel Latency Breakdown + Pruning Ablation + Adaptive Routing
# ==============================================================================
fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(7.2, 2.38), gridspec_kw={'width_ratios': [1.22, 0.92, 0.96]})

# (a) Per-regime stacked latency breakdown: CELF++ vs DAP-Selector
reg_names = [r[0] for r in REGIMES]
reg_short = ['Rout.', 'Sparse', 'Urban-\nSkew', 'Viral']
lat_g = df_lat.groupby('regime').mean(numeric_only=True).reindex(reg_names)
x = np.arange(len(reg_names))
bw = 0.35

# CELF++ stacked bar (left)
ax0.bar(x - bw/2, lat_g['celf_build_ms'], width=bw, color='#5B7FA6', edgecolor='#333333', lw=0.5, label='CELF++ Index')
ax0.bar(x - bw/2, lat_g['celf_queue_ms'], bottom=lat_g['celf_build_ms'], width=bw, color='#A8C2DC', edgecolor='#333333', lw=0.5, label='CELF++ Queue')

# DAP-Selector stacked bar (right)
ax0.bar(x + bw/2, lat_g['dap_prep_ms'], width=bw, color=C_ORANGE, edgecolor='#333333', lw=0.5, label='DAP Prep+PreQ')
ax0.bar(x + bw/2, lat_g['dap_build_ms'], bottom=lat_g['dap_prep_ms'], width=bw, color=C_RED, edgecolor='#333333', lw=0.5, label='DAP Index')
ax0.bar(x + bw/2, lat_g['dap_scan_ms'], bottom=lat_g['dap_prep_ms'] + lat_g['dap_build_ms'], width=bw, color='#F2B5B8', edgecolor='#333333', lw=0.5, label='DAP PIICmax')

# Speedup callouts on Urban-Skew and Viral
for idx_r, lbl in [(2, '5.2$\\times$'), (3, '6.8$\\times$')]:
    c_tot = lat_g['celf_total_ms'].iloc[idx_r]
    d_tot = lat_g['dap_total_ms'].iloc[idx_r]
    ax0.annotate(lbl, xy=(idx_r + bw/2, d_tot + 3), xytext=(idx_r + bw/2 + 0.14, d_tot + 48),
                 ha='center', fontsize=6.8, fontweight='bold', color='#A62B2E',
                 bbox=dict(boxstyle='round,pad=0.12', facecolor='white', edgecolor='none', alpha=0.88),
                 arrowprops=dict(arrowstyle='->', color='#A62B2E', lw=0.75))

ax0.set_xticks(x)
ax0.set_xticklabels(reg_short)
ax0.set_ylabel('Mean Latency (ms)')
ax0.set_title('(a) Latency Breakdown (CELF++ vs. DAP)', pad=4, fontweight='bold')
ax0.set_ylim(0, 222)
ax0.grid(axis='y', linestyle=':', alpha=0.45)
ax0.legend(loc='upper left', frameon=True, framealpha=0.92, fontsize=6.1, ncol=1, handlelength=1.1, labelspacing=0.22)

# (b) Lossless Pruning Ablation
schemes = ['Sat-\nOnly', 'Direct', 'Unif.', 'PIIC-\nSum', 'PIICmax\n(ours)']
exact_k = [16.640, 16.545, 15.880, 15.471, 13.284]
colors_b = ['#A6BDD7', '#8CA9CE', '#7395C4', '#5A81BA', C_RED]
bars = ax1.bar(schemes, exact_k, color=colors_b, width=0.58, edgecolor='#333333', lw=0.5)
for b, val in zip(bars, exact_k):
    ax1.text(b.get_x() + b.get_width()/2, val + 0.35, f'{val:.1f}k', ha='center', va='bottom', fontsize=6.7)
ax1.set_ylabel('Exact Checks / Pass ($\\times 10^3$)')
ax1.set_title('(b) Lossless Pruning ($m$=1200)', pad=4, fontweight='bold')
ax1.set_ylim(0, 23.2)
ax1.grid(axis='y', linestyle=':', alpha=0.45)
ax1.annotate('93.02% pruned\n(-20.2% vs Sat)', xy=(4, 14.9), xytext=(2.15, 19.4),
             ha='center', fontsize=6.5, fontweight='bold', color='#A62B2E',
             arrowprops=dict(arrowstyle='->', color='#A62B2E', lw=0.75, connectionstyle='arc3,rad=-0.12'))

# (c) Adaptive PreQ Routing Across 4 Regimes
cf_mask = (base['split'] == 'confirm').to_numpy()
cf_base = base[cf_mask].copy().reset_index(drop=True)
w_time = BUDGETS[chosen_default[cf_mask]]
w_world = BUDGETS[ch_world[cf_mask]]
mean_wt = [w_time[cf_base['regime'] == r].mean() for r in reg_names]
mean_ww = [w_world[cf_base['regime'] == r].mean() for r in reg_names]
b1 = ax2.bar(x - bw/2, mean_wt, width=bw, color=C_RED, edgecolor='#333333', lw=0.5, label='DAP (Latency)')
b2 = ax2.bar(x + bw/2, mean_ww, width=bw, color=C_BLUE, edgecolor='#333333', lw=0.5, label='PreQ-World')
for b, val in zip(b1, mean_wt):
    ax2.text(b.get_x() + b.get_width()/2, val + 2.5, f'{val:.0f}', ha='center', va='bottom', fontsize=6.6, color='#A62B2E', fontweight='bold')
for b, val in zip(b2, mean_ww):
    ax2.text(b.get_x() + b.get_width()/2, val + 2.5, f'{val:.0f}', ha='center', va='bottom', fontsize=6.6, color=C_BLUE)
ax2.set_xticks(x)
ax2.set_xticklabels(reg_short)
ax2.set_ylabel('Allocated Worlds $W$')
ax2.set_title('(c) Adaptive PreQ Routing', pad=4, fontweight='bold')
ax2.set_ylim(0, 140)
ax2.grid(axis='y', linestyle=':', alpha=0.45)
ax2.legend(loc='upper right', frameon=True, framealpha=0.92, fontsize=6.3)

plt.tight_layout(w_pad=0.9)
fig.savefig(FIG_DIR / 'pruning_and_routing.pdf', bbox_inches='tight')
plt.close(fig)

# ==============================================================================
# Figure 5: Urban-Skew 10x10 Spatial Fulfillment & Hotspot Recovery Heatmap
# ==============================================================================
fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.22))
panel_specs = [
    ('PIANO',        "PIANO (TCSS'23)"),
    ('OneRound_BwA', "OneRound-BwA (KDD'26)"),
    ('DQNSelector',  "DQNSelector (SIGIR'24)"),
    ('DAP_Selector', "DAP-Selector (ours)"),
]

im = None
for ax, (key_arr, title) in zip(axes, panel_specs):
    mat = 100.0 * sp_npz[key_arr].mean(axis=0).reshape(10, 10)  # Mean over 16 confirm graphs
    overall = mat.mean()
    hotspot = mat[:2, :].mean()
    im = ax.imshow(mat, cmap='YlGnBu', vmin=10, vmax=92, aspect='equal')

    # Dashed highlight box around the 20 downtown 3x-demand hotspots (rows 0..1)
    rect = patches.Rectangle((-0.48, -0.48), 9.96, 1.96, linewidth=1.4,
                             edgecolor='#D9381E', facecolor='none', linestyle='--')
    ax.add_patch(rect)
    ax.set_title(f'{title}\nEC: {overall:.1f}% | Hotspots: {hotspot:.1f}%', fontsize=7.4, pad=4,
                 fontweight=('bold' if key_arr == 'DAP_Selector' else 'normal'),
                 color=(C_BLUE if key_arr == 'DAP_Selector' else '#111111'))
    ax.set_xticks([0, 4, 9])
    ax.set_xticklabels(['1', '5', '10'], fontsize=6.8)
    ax.set_yticks([0, 1, 5, 9])
    ax.set_yticklabels(['1', '2', '6', '10'], fontsize=6.8)
    ax.set_xlabel('Grid Col', fontsize=7.0, labelpad=2)

axes[0].set_ylabel('Grid Row (1--2: Hotspots)', fontsize=7.1, labelpad=2)
axes[0].text(4.5, 0.52, '3x Hotspots', ha='center', va='center', fontsize=6.2,
             color='white', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.14', facecolor='#D9381E', alpha=0.80, edgecolor='none'))

cbar_ax = fig.add_axes([0.16, -0.02, 0.68, 0.045])
cbar = fig.colorbar(im, cax=cbar_ax, orientation='horizontal')
cbar.set_label('Mean Regional Demand Fulfillment (%) across 16 Unseen Confirmation Graphs (Urban-Skew, $k$=180)', fontsize=7.3)
cbar.ax.tick_params(labelsize=7.0)

fig.subplots_adjust(left=0.06, right=0.99, top=0.84, bottom=0.14, wspace=0.22)
fig.savefig(FIG_DIR / 'regional_fulfillment_tmc.pdf', bbox_inches='tight')
plt.close(fig)

# ==============================================================================
# Figure 6: 2-Panel (a) Dynamic Mobile Link Churn + (b) Offline Bernstein Audit
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.35))

# (a) Dynamic Mobile Social-Link Churn
piv_ec = df_ch.pivot_table(index='method', columns='churn_pct', values='ec', aggfunc='mean')
piv_ms = df_ch.pivot_table(index='method', columns='churn_pct', values='ms', aggfunc='mean')
churns = [0, 5, 10, 20]

styles = [
    ('DAP-Selector',  '*-',  C_RED,    7.5, 1.7, 'DAP-Selector (19--23 ms)'),
    ('CELF++',        's--', C_DARK,   4.3, 1.2, 'CELF++ (95--119 ms)'),
    ('DAP-Stale',     'o:',  C_BLUE,   4.2, 1.2, 'DAP-Stale (no re-dispatch)'),
    ('DQNSelector',   'D-.', C_ORANGE, 4.2, 1.2, "DQNSelector (65--70 ms)"),
    ('OneRound-BwA',  '^--', C_GREEN,  4.4, 1.2, "OneRound-BwA (416--719 ms)"),
]
for mname, fmt, col, ms_sz, lw, lbl in styles:
    vals = [piv_ec.loc[mname, c] for c in churns]
    ax1.plot(churns, vals, fmt, color=col, ms=ms_sz, lw=lw, label=lbl, zorder=(6 if mname == 'DAP-Selector' else 4))

# Annotate 20% churn advantage
y_dap20 = piv_ec.loc['DAP-Selector', 20]
y_or20  = piv_ec.loc['OneRound-BwA', 20]
ax1.annotate('+3.86 pp vs. OneRound\n(22$\\times$ faster)', xy=(20, y_dap20 - 0.14), xytext=(14.5, 52.35),
             ha='center', fontsize=6.3, fontweight='bold', color='#A62B2E',
             bbox=dict(boxstyle='round,pad=0.14', facecolor='white', edgecolor='none', alpha=0.88),
             arrowprops=dict(arrowstyle='->', color='#A62B2E', lw=0.75))
ax1.set_xticks(churns)
ax1.set_xticklabels(['0%', '5%', '10%', '20%'])
ax1.set_xlabel('Directed Mobile Social-Link Churn Rate ($\\rho$)')
ax1.set_ylabel('Mean Expected Coverage (%)')
ax1.set_title('(a) Dynamic Social-Link Churn (Urban-Skew, $k$=180)', pad=4, fontweight='bold')
ax1.set_ylim(48.8, 57.5)
ax1.grid(True, linestyle=':', alpha=0.45)
ax1.legend(loc='lower left', frameon=True, framealpha=0.92, fontsize=6.3)

# (b) Offline Paired Empirical Bernstein Audit
ns = np.array([256, 1024, 4096, 16384])
mean_ub = np.array([5.45668, 1.11897, 0.28081, 0.09918])
max_ub  = np.array([11.59000, 2.22151, 0.63011, 0.23186])
meas    = np.array([0.02843, 0.02931, 0.02949, 0.02929])
certs   = ['3/16', '3/16', '4/16', '15/16']
xpos = np.arange(len(ns))

ax2.plot(xpos, max_ub, '^--', color=C_RED, lw=1.25, ms=4.8, label='Max 95% UB')
ax2.plot(xpos, mean_ub, 'o-', color=C_BLUE, lw=1.5, ms=4.8, label='Mean 95% UB')
ax2.plot(xpos, meas, 's:', color=C_GREEN, lw=1.25, ms=4.4, label='Measured Loss')
ax2.axhline(0.20, color='#555555', linestyle='-.', lw=0.9, label='0.20 pp Target')
for xi, yi, ct in zip(xpos, mean_ub, certs):
    ax2.annotate(ct, (xi, yi), xytext=(0, -11), textcoords='offset points',
                 ha='center', fontsize=7.0, fontweight='bold', color=C_BLUE)

ax2.set_yscale('log')
ax2.set_xticks(xpos)
ax2.set_xticklabels([str(v) for v in ns])
ax2.set_xlabel('Independent Audit Worlds ($n$)')
ax2.set_ylabel('Paired Coverage Loss (pp)')
ax2.set_title('(b) Offline Paired Empirical Bernstein Audit', pad=4, fontweight='bold')
ax2.set_ylim(0.015, 22)
ax2.grid(True, which='major', linestyle=':', alpha=0.45)
ax2.legend(loc='upper right', frameon=True, framealpha=0.92, fontsize=6.6)

plt.tight_layout(w_pad=1.0)
fig.savefig(FIG_DIR / 'robustness_and_audit.pdf', bbox_inches='tight')
plt.close(fig)

print("Successfully generated all 4 upgraded TMC vector figures (v4)!")
