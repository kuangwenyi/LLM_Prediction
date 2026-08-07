"""05_regen_figures: regenerate every manuscript and supplement figure from the
released prediction arrays, at 600 DPI (Times/Nimbus serif), saved directly under
their final manuscript names.

Function -> figure map:
    fig3  -> Figure 1  (ROC and precision-recall)      fig9  -> Figure 4  (cost-grid winner)
    fig7  -> Figure 2  (LLM/G1 score dist. and CDF)     fig4  -> Figure 5  (policy cost curves)
    fig10 -> Figure 3  (reliability diagrams; raw +     fig5  -> Figure 6  (selective-escalation frontier)
             isotonic, threshold line, below-p* count)  fig6  -> Figure 7  (OOT AUC by date-sorted quartile)
    fig11 -> Figure M1 (deployment decision matrix)

Supplement schematics/scatter:
    fig8   -> Figure K1 (prior-tracking scatter, de-identified rows)
    fig_k2 -> Figure K2 (architecture-audit framework schematic)
    fig_k3 -> Figure K3 (operational workflow schematic)
"""
import os, sys, time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, brier_score_loss

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get('MLWA_ROOT', os.path.abspath(os.path.join(HERE, '..')))
INP  = os.path.join(ROOT, 'inputs')
FIG  = os.path.join(ROOT, 'figures')
os.makedirs(FIG, exist_ok=True)

from matplotlib import font_manager as _fm
def _resolve_tnr():
    cands = ['Times New Roman','Times','Nimbus Roman','Liberation Serif','DejaVu Serif','serif']
    inst = {f.name for f in _fm.fontManager.ttflist}
    for c in cands:
        if c in inst: return c
    return 'serif'
_FONT = _resolve_tnr()
plt.rcParams['font.family'] = _FONT
plt.rcParams['font.serif']  = ['Times New Roman','Times','Nimbus Roman','Liberation Serif','DejaVu Serif']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

C_FP, C_FN = 35.0, 350.0
P_STAR = C_FP / (C_FP + C_FN)
LLM_INFER_1K = 1.80          # GPT-4o/G1 API cost per 1,000 shipments scored

def load():
    h_path = os.path.join(INP, 'strict_parity_holdout_scores_v8.npz')
    o_path = os.path.join(INP, 'strict_parity_oot_v8.npz')
    for p in (h_path, o_path):
        if not os.path.exists(p):
            sys.exit(f'[fatal] missing {p}; run 01-04 first.')
    return np.load(h_path), np.load(o_path)

def cost_per_1k(p, y, t):
    a = (p >= t).astype(int)
    fp = ((a == 1) & (y == 0)).sum()
    fn = ((a == 0) & (y == 1)).sum()
    return float((C_FP * fp + C_FN * fn) / len(y) * 1000.0)

def save(fig, name, tight=True):
    out = os.path.join(FIG, name)
    if tight:
        fig.tight_layout()
    fig.savefig(out, dpi=600, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  -> {name}')

PANEL_COLORS = {
    'LLM / G1':   '#d62728',
    'XGB strict': '#1f77b4',
    'LGB strict': '#2ca02c',
    'LR / raw':   '#9467bd',
    'Ensemble':   '#17becf',
}

def holdout_panel(H):
    return {
        'LLM / G1':   np.asarray(H['llm_g1']),
        'XGB strict': np.asarray(H['xgb_strict_cal']),
        'LGB strict': np.asarray(H['lgb_strict_cal']),
        'LR / raw':   np.asarray(H['lr_raw_strict']),
        'Ensemble':   np.asarray(H['ensemble_strict']),
    }

# =========================================================
def fig3(H):
    from sklearn.metrics import roc_auc_score, average_precision_score
    y = np.asarray(H['y_hold'])
    scores = holdout_panel(H)
    base = float(y.mean())

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5))

    # ---- ROC panel (with AUC in legend) ----
    for name, p in scores.items():
        fpr, tpr, _ = roc_curve(y, p)
        auc = roc_auc_score(y, p)
        axes[0].plot(fpr, tpr, color=PANEL_COLORS[name], lw=1.6,
                     solid_capstyle='round', label=f'{name} (AUC {auc:.3f})')
    axes[0].plot([0, 1], [0, 1], color='#9e9e9e', ls=(0, (4, 4)), lw=1.0, label='Chance')
    axes[0].set_xlabel('False positive rate'); axes[0].set_ylabel('True positive rate')
    axes[0].set_title(f'ROC curve ({len(y):,}-shipment evaluation fold)')
    axes[0].set_xlim(-0.01, 1.01); axes[0].set_ylim(-0.01, 1.01)
    axes[0].set_aspect('equal', adjustable='box')
    axes[0].grid(True, color='#e8e8e8', lw=0.6)
    axes[0].set_axisbelow(True)
    axes[0].legend(loc='lower right', frameon=True, framealpha=0.92,
                   edgecolor='#cccccc', fontsize=8.5, handlelength=1.6)

    # ---- Precision-Recall panel ----
    # Plot the monotone (non-increasing) upper envelope of precision vs recall.
    # sklearn returns precision/recall sorted by increasing threshold; the
    # decision-relevant PR curve is the achievable frontier, so we take a running
    # maximum of precision from high recall to low recall. This removes the
    # sawtooth that makes the raw step plot look noisy while staying faithful to
    # the achievable operating points.
    for name, p in scores.items():
        prec, rec, _ = precision_recall_curve(y, p)
        ap = average_precision_score(y, p)
        # precision_recall_curve returns arrays ordered by increasing recall? No:
        # recall is decreasing as threshold increases. Sort by recall ascending.
        order = np.argsort(rec)
        rec_s, prec_s = rec[order], prec[order]
        # achievable frontier: for each recall, the best precision at >= that recall
        prec_env = np.maximum.accumulate(prec_s[::-1])[::-1]
        axes[1].plot(rec_s, prec_env, color=PANEL_COLORS[name], lw=1.8,
                     solid_capstyle='round', label=f'{name} (AP {ap:.3f})')
    axes[1].axhline(base, ls=(0, (4, 4)), color='#9e9e9e', lw=1.0,
                    label=f'Base rate ({base:.3f})')
    axes[1].set_xlabel('Recall'); axes[1].set_ylabel('Precision')
    axes[1].set_title('Precision-Recall curve')
    axes[1].set_xlim(-0.01, 1.01); axes[1].set_ylim(base - 0.05, 1.02)
    axes[1].set_aspect('equal', adjustable='box')
    axes[1].grid(True, color='#e8e8e8', lw=0.6)
    axes[1].set_axisbelow(True)
    axes[1].legend(loc='lower left', frameon=True, framealpha=0.92,
                   edgecolor='#cccccc', fontsize=8.5, handlelength=1.6)

    save(fig, 'Figure 1.png')

def fig4(H):
    y = np.asarray(H['y_hold']); N = len(y)
    scores = holdout_panel(H)
    fa = float(C_FP * (y == 0).sum() / N * 1000.0)
    fn_c = float(C_FN * (y == 1).sum() / N * 1000.0)
    fig, ax = plt.subplots(figsize=(7, 4))
    ts = np.linspace(0.01, 0.99, 99)
    for name, p in scores.items():
        costs = [cost_per_1k(p, y, t) for t in ts]
        ax.plot(ts, costs, label=name, color=PANEL_COLORS[name], lw=1.5)
    ax.axvline(P_STAR, color='#404040', lw=1.4, label=f'$p^*$ = {P_STAR:.3f}')
    ax.axhline(fa, color='gray', lw=0.8, ls=':', label=f'Flag-All (${fa:,.0f}/1k)')
    ax.axhline(fn_c, color='gray', lw=0.8, ls='--', label=f'Flag-None (${fn_c:,.0f}/1k)')
    ax.set_xlabel('Decision threshold $t$'); ax.set_ylabel('Cost per 1,000 shipments ($)')
    ax.set_title('Policy frontier: cost vs decision threshold')
    ax.set_ylim(0, fn_c * 1.05)
    ax.legend(loc='lower right')
    save(fig, 'Figure 5.png')

# =========================================================
#  Figure 5 - Selective Escalation Frontier (scatter)
#  Each architecture is a single labeled point on:
#    panel (a): escalation share vs AUC
#    panel (b): escalation share vs net benefit per 1k ($)
#  Net benefit is computed against the Flag-All baseline so positive = saved.
# =========================================================
def fig5(H):
    # Figure 6: selective-escalation frontier (hand-placed leader labels, 0717 layout).
    y = np.asarray(H['y_hold']); N = len(y)
    p_llm   = np.asarray(H['llm_g1'])
    p_xgb   = np.asarray(H['xgb_strict_cal'])
    p_lgb   = np.asarray(H['lgb_strict_cal'])
    p_lrraw = np.asarray(H['lr_raw_strict'])
    p_ens   = np.asarray(H['ensemble_strict'])
    FS = 8.5
    fa = float(C_FP * (y == 0).sum() / N * 1000.0)

    # Net benefit is charged the API cost of every LLM call the architecture makes,
    # so it matches the vs-Flag-All column of Table 3. Only LLM/G1 (every shipment)
    # and Hybrid 50% (half the shipments) call the model.
    LLM_SHARE = {'LLM / G1': 1.0, 'Hybrid 50%': 0.5}

    def anb(p, infer_1k):
        a = (p >= P_STAR).astype(int)
        fp = ((a == 1) & (y == 0)).sum()
        fn = ((a == 0) & (y == 1)).sum()
        cost = (C_FP * fp + C_FN * fn) / N * 1000.0 + infer_1k
        return roc_auc_score(y, p), fa - cost, 100.0 * a.mean()

    rank = np.argsort(np.abs(p_xgb - P_STAR)); K = N // 2
    p_hyb = np.array(p_xgb, dtype=float); p_hyb[rank[:K]] = np.asarray(p_llm, float)[rank[:K]]

    COL = {'LLM / G1':'#d62728','XGB':'#1f77b4','LGB':'#2ca02c',
           'LR / raw':'#9467bd','Ensemble':'#17becf','Hybrid 50%':'#7f7f7f'}
    MRK = {'LLM / G1':'o','XGB':'^','LGB':'s','LR / raw':'D','Ensemble':'*','Hybrid 50%':'P'}
    vals = {n: anb(np.asarray(p, float), LLM_INFER_1K * LLM_SHARE.get(n, 0.0)) for n, p in
            [('LLM / G1', p_llm), ('XGB', p_xgb), ('LGB', p_lgb),
             ('LR / raw', p_lrraw), ('Ensemble', p_ens), ('Hybrid 50%', p_hyb)]}

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.7))

    def lab(ax, text, xy, off, c, arrow=True, ha=None, va='center'):
        if ha is None:
            ha = 'left' if off[0] > 0 else ('right' if off[0] < 0 else 'center')
        kw = dict(xytext=off, textcoords='offset points', fontsize=FS,
                  color=c, weight='bold', ha=ha, va=va)
        if arrow:
            kw['arrowprops'] = dict(arrowstyle='-', color=c, lw=0.7, shrinkA=0, shrinkB=6)
        ax.annotate(text, xy, **kw)

    def mk(ax, n, xy):
        ax.scatter(xy[0], xy[1], s=170, color=COL[n], marker=MRK[n],
                   edgecolor='black', lw=0.7, zorder=3)

    # ----- panel (a): escalation share vs AUC -----
    ax = axes[0]
    A = {n: (vals[n][2], vals[n][0]) for n in vals}
    for n, xy in A.items():
        mk(ax, n, xy)
    lab(ax, 'LR / raw',   A['LR / raw'],   (0, 15),    COL['LR / raw'], arrow=False, ha='center', va='bottom')
    lab(ax, 'Ensemble',   A['Ensemble'],   (30, 20),   COL['Ensemble'])
    lab(ax, 'LLM / G1',   A['LLM / G1'],   (38, 6),    COL['LLM / G1'])
    lab(ax, 'LGB',        A['LGB'],        (-18, -40), COL['LGB'])
    lab(ax, 'XGB',        A['XGB'],        (-6, -48),  COL['XGB'])
    lab(ax, 'Hybrid 50%', A['Hybrid 50%'], (36, -26),  COL['Hybrid 50%'])
    ax.scatter(100.0, 0.5, s=170, color='#404040', marker='X', edgecolor='black', lw=0.7, zorder=3)
    lab(ax, 'Flag-All', (100.0, 0.5), (0, 15), '#404040', arrow=False, ha='center', va='bottom')
    ax.axhline(0.5, color='gray', lw=0.6, ls=':', label='Chance (AUC=0.5)')
    ax.set_xlabel('Escalation share (% of shipments flagged at p*)')
    ax.set_ylabel('Holdout AUC')
    ax.set_title('(a) Escalation share vs AUC')
    ax.set_xlim(83, 110); ax.set_ylim(0.45, 0.92)
    ax.grid(alpha=0.25); ax.legend(loc='lower left', frameon=False)

    # ----- panel (b): escalation share vs net benefit -----
    ax = axes[1]
    B = {n: (vals[n][2], vals[n][1]) for n in vals}
    for n, xy in B.items():
        mk(ax, n, xy)
    def money(n):
        return '{} (${:+,.0f}/1k)'.format(n, vals[n][1])
    lab(ax, money('LR / raw'),   B['LR / raw'],   (0, 15),    COL['LR / raw'], arrow=False, ha='center', va='bottom')
    lab(ax, money('Ensemble'),   B['Ensemble'],   (30, 16),   COL['Ensemble'])
    lab(ax, money('LGB'),        B['LGB'],        (-42, 18),  COL['LGB'])
    lab(ax, money('LLM / G1'),   B['LLM / G1'],   (46, 12),   COL['LLM / G1'])
    lab(ax, money('Hybrid 50%'), B['Hybrid 50%'], (50, -26),  COL['Hybrid 50%'])
    lab(ax, money('XGB'),        B['XGB'],        (16, -2),   COL['XGB'], arrow=False, ha='left')
    ax.scatter(100.0, 0.0, s=170, color='#404040', marker='X', edgecolor='black', lw=0.7, zorder=3)
    lab(ax, 'Flag-All ($0/1k)', (100.0, 0.0), (0, -16), '#404040', arrow=False, ha='center', va='top')
    ax.axhline(0, color='#404040', lw=1.0, label='Flag-All baseline')
    ax.set_xlabel('Escalation share (% of shipments flagged at p*)')
    ax.set_ylabel('Net benefit vs Flag-All ($/1,000 shipments)')
    ax.set_title('(b) Escalation share vs net benefit / 1k')
    ax.set_xlim(83, 110)
    nb_vals = [vals[n][1] for n in vals]
    pad = max(90, max(abs(v) for v in nb_vals) * 0.45)
    ax.set_ylim(min(nb_vals) - pad, max(nb_vals) + pad)
    ax.grid(alpha=0.25); ax.legend(loc='lower right', frameon=False)

    fig.suptitle('Selective-escalation frontier (N = {:,})'.format(N), y=1.01, fontsize=12.8)
    fig.tight_layout()
    save(fig, 'Figure 6.png')

def fig6(O):
    """Manuscript Figure 7 - out-of-time AUC by DATE-SORTED chronological quartile."""
    import json
    y_o = np.asarray(O['y_oot']); n = len(y_o)
    order = np.load(os.path.join(INP, 'oot_depart_order.npy'))
    bounds = json.load(open(os.path.join(INP, 'oot_quartile_bounds.json')))
    assert len(order) == n, 'chronological order array does not match the OOT fold'
    oot_scr = {
        'LLM / G1':    np.asarray(O['p_llm_oot']),
        'LR / raw':    np.asarray(O['p_lr_raw_oot']),
        'XGB cal':     np.asarray(O['p_xgb_oot']),
        'LR / priors': np.asarray(O['p_lr_priors_oot']),
    }
    q = n // 4
    slices = [order[i * q:((i + 1) * q if i < 3 else n)] for i in range(4)]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    colors = {'LLM / G1': '#d62728', 'LR / raw': '#9467bd',
              'XGB cal': '#1f77b4', 'LR / priors': '#7f7f7f'}
    markers = {'LLM / G1': 'o', 'LR / raw': 'D', 'XGB cal': '^', 'LR / priors': 's'}
    x = np.arange(1, 5)
    for name, p in oot_scr.items():
        aucs = [roc_auc_score(y_o[pos], p[pos]) for pos in slices]
        ax.plot(x, aucs, marker=markers[name], ls='-', label=name,
                color=colors[name], lw=1.6, ms=6)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Q{i+1}\n{bounds[i]['start'][5:10]} to {bounds[i]['end'][5:10]}"
                        for i in range(4)])
    ax.set_xlabel('Chronological quartile of the out-of-time fold (sorted by scheduled departure)')
    ax.set_ylabel('Within-quartile AUC')
    ax.set_title(f'Out-of-time discrimination by chronological quartile '
                 f'({n:,}-shipment fold)')
    ax.legend(loc='lower left', frameon=True, framealpha=0.92, edgecolor='#cccccc')
    ax.grid(True, alpha=0.3)
    save(fig, 'Figure 7.png')

def fig7(H):
    p_llm = np.asarray(H['llm_g1'])
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3))
    axes[0].hist(p_llm, bins=50, color='#d62728', edgecolor='black', lw=0.4, alpha=0.8)
    axes[0].axvline(P_STAR, color='#404040', lw=1.4, label=f'$p^*$ = {P_STAR:.3f}')
    axes[0].set_xlabel('Predicted cancellation probability (LLM / G1)')
    axes[0].set_ylabel('Count')
    axes[0].set_title(f'LLM / G1 score distribution ({len(p_llm):,} shipments)')
    axes[0].legend(loc='upper right')
    s = np.sort(p_llm)
    cdf = np.arange(1, len(s) + 1) / len(s)
    axes[1].plot(s, cdf, color='#d62728', lw=1.5, label='LLM / G1 CDF')
    axes[1].axvline(P_STAR, color='#404040', lw=1.4, label=f'$p^*$ = {P_STAR:.3f}')
    axes[1].axvline(float(s.min()), color='gray', ls='--', lw=1.0, label=f'min p = {s.min():.2f}')
    axes[1].set_xlabel('Probability threshold $t$')
    axes[1].set_ylabel(r'Pr(LLM score $\leq t$)')
    axes[1].set_title('LLM / G1 empirical CDF')
    axes[1].legend(loc='upper left')
    save(fig, 'Figure 2.png')

# =========================================================
#  Figure 9 (REPLACED) - Cost-grid winner heatmap
#  For each (CFP, CFN) in a 20x20 grid, compute the architecture that
#  minimizes total expected cost on the holdout. Color cells by winner.
#  Star the published operating point (35, 350).
# =========================================================
def fig9(H):
    y = np.asarray(H['y_hold']); N = len(y)
    cands = [
        ('Flag-All',    None,                              '#d3d3d3'),
        ('LLM / G1',    np.asarray(H['llm_g1']),           '#d62728'),
        ('XGB',         np.asarray(H['xgb_strict_cal']),   '#1f77b4'),
        ('LGB',         np.asarray(H['lgb_strict_cal']),   '#2ca02c'),
        ('LR / raw',    np.asarray(H['lr_raw_strict']),    '#9467bd'),
        ('Ensemble',    np.asarray(H['ensemble_strict']),  '#17becf'),
    ]
    cfp_grid = np.linspace(10, 200, 20)
    cfn_grid = np.linspace(100, 800, 20)
    winners = np.zeros((len(cfn_grid), len(cfp_grid)), dtype=int)
    n_pos = (y == 1).sum(); n_neg = (y == 0).sum()
    for j, cfp in enumerate(cfp_grid):
        for i, cfn in enumerate(cfn_grid):
            ps = cfp / (cfp + cfn)
            best = 0; best_cost = cfp * n_neg / N * 1000.0  # Flag-All cost
            for k, (name, p, _c) in enumerate(cands):
                if p is None:
                    continue
                a = (p >= ps).astype(int)
                fp = ((a == 1) & (y == 0)).sum()
                fn = ((a == 0) & (y == 1)).sum()
                cost = (cfp * fp + cfn * fn) / N * 1000.0
                if cost < best_cost - 1e-6:
                    best_cost = cost; best = k
            winners[i, j] = best

    from matplotlib.colors import ListedColormap
    cmap = ListedColormap([c for _, _, c in cands])
    fig, ax = plt.subplots(figsize=(6.3, 4.3))
    im = ax.imshow(winners, origin='lower', cmap=cmap, vmin=0, vmax=len(cands) - 1,
                   extent=[cfp_grid[0], cfp_grid[-1], cfn_grid[0], cfn_grid[-1]],
                   aspect='auto', alpha=0.95)
    # Star the published operating point
    ax.scatter([C_FP], [C_FN], s=250, marker='*', color='gold',
               edgecolor='black', lw=1.2, zorder=5, label="Paper's operating point (35, 350)")
    ax.annotate(f"  $p^*$ = {P_STAR:.3f}", (C_FP, C_FN), xytext=(10, -4),
                textcoords='offset points', fontsize=10, color='black', weight='bold')
    ax.set_xlabel(r'Cost of false positive $C_{FP}$ (\$)')
    ax.set_ylabel(r'Cost of false negative $C_{FN}$ (\$)')
    ax.set_title(r'Cost-grid winner: architecture that minimizes \$/1k by ($C_{FP}$, $C_{FN}$)')
    # legend with one patch per architecture, with win count
    counts = np.bincount(winners.ravel(), minlength=len(cands))
    handles = [mpatches.Patch(color=c, label=f'{name} ({counts[k]}/{winners.size} cells)')
               for k, (name, _, c) in enumerate(cands)]
    handles.append(plt.Line2D([0], [0], marker='*', color='w', markerfacecolor='gold',
                              markersize=14, markeredgecolor='black', label="Paper's op point (35, 350)"))
    ax.legend(handles=handles, loc='upper left', frameon=True, fontsize=9)
    save(fig, 'Figure 4.png')

def fig10(H):
    """Manuscript Figure 3 - reliability diagrams (10 quantile bins).

    Panels match the text exactly: the raw LLM lattice, the cross-fitted
    isotonic remap of that lattice, calibrated XGBoost and LR/raw.  The
    cost-implied threshold is drawn in each panel and the number of scores that
    fall below it is printed in the panel title, so the calibration-versus-support
    distinction the section makes is legible from the figure alone.
    """
    y = np.asarray(H['y_hold'])
    cal_path = os.path.join(INP, 'llm_calibrated_holdout_scores.npz')
    if not os.path.exists(cal_path):
        raise SystemExit('[fatal] run 04b_calibrate_llm.py before 05_regen_figures.py')
    C = np.load(cal_path)
    panels = [
        ('LLM / G1 (raw)',      np.asarray(H['llm_g1'])),
        ('LLM / G1 (isotonic)', np.asarray(C['g1_isotonic'])),
        ('XGB strict (cal)',    np.asarray(H['xgb_strict_cal'])),
        ('LR / raw',            np.asarray(H['lr_raw_strict'])),
    ]
    colours = {'LLM / G1 (raw)': '#d62728', 'LLM / G1 (isotonic)': '#ff7f0e',
               'XGB strict (cal)': '#1f77b4', 'LR / raw': '#9467bd'}
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 5.4))
    for ax, (name, p) in zip(axes.flat, panels):
        edges = np.unique(np.quantile(p, np.linspace(0, 1, 11)))
        conf, acc = [], []
        for i in range(len(edges) - 1):
            hi = edges[i + 1] + (1e-12 if i == len(edges) - 2 else 0.0)
            m = (p >= edges[i]) & (p < hi)
            if m.sum() < 10:
                continue
            conf.append(p[m].mean()); acc.append(y[m].mean())
        ax.plot([0, 1], [0, 1], 'k--', lw=0.8, label='Perfect calibration')
        ax.plot(conf, acc, 'o-', color=colours[name], lw=1.5, ms=4, label=name)
        ax.axvline(P_STAR, color='#404040', lw=1.0, ls=':', label=f'$p^*$ = {P_STAR:.3f}')
        n_below = int((p < P_STAR).sum())
        ax.set_xlabel('Predicted probability'); ax.set_ylabel('Empirical positive rate')
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_title(f'{name}\nBrier {brier_score_loss(y, p):.3f} | '
                     f'{n_below:,} of {len(y):,} below $p^*$', fontsize=9.5)
        ax.legend(loc='upper left', fontsize=7.5)
    save(fig, 'Figure 3.png')


def fig8(H):
    """Supplement Figure K1 - prior-tracking behaviour of the prompted LLM."""
    import json as _json
    import pandas as _pd
    rows_path = os.path.join(INP, 'llm_row_data_v8_holdout_deid.json')
    if not os.path.exists(rows_path):
        print('  (skipping fig8: de-identified prompt rows not present)')
        return
    df = _pd.DataFrame(_json.load(open(rows_path)))
    prior = _pd.to_numeric(df['carrier_cancel_rate'], errors='coerce').fillna(0).values
    p = np.asarray(H['llm_g1'], float)
    slope, intercept = np.polyfit(prior, p, 1)
    r = float(np.corrcoef(prior, p)[0, 1])
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.scatter(prior, p, s=5, alpha=0.12, color='#d62728', edgecolor='none')
    xs = np.linspace(prior.min(), prior.max(), 100)
    ax.plot(xs, slope * xs + intercept, color='#404040', lw=1.6,
            label=f'OLS fit: slope {slope:.2f}, r = {r:.3f}')
    ax.plot([0, 1], [0, 1], ls=(0, (4, 4)), lw=1.0, color='#9e9e9e', label='45-degree line')
    ax.axhline(P_STAR, color='#1f77b4', lw=1.0, ls=':', label=f'$p^*$ = {P_STAR:.3f}')
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel('Carrier empirical-Bayes cancellation prior supplied in the prompt')
    ax.set_ylabel('LLM / G1 textual probability')
    ax.set_title(f'Prior tracking of the prompted LLM (N = {len(p):,})')
    ax.legend(loc='upper left', frameon=True, framealpha=0.92, edgecolor='#cccccc')
    ax.grid(True, alpha=0.25)
    save(fig, 'Figure K1.png')


# =========================================================
#  Figure 11 (NEW) - Deployment decision matrix (2x2)
#  Picks the deployment winner across (cost asymmetry low/high) x
#  (data-generating process stationary/non-stationary).
# =========================================================
def fig11(H, O):
    y_h = np.asarray(H['y_hold']); Nh = len(y_h)
    y_o = np.asarray(O['y_oot']);   No = len(y_o)

    def cost(p, y, thr, cfp, cfn):
        a = (p >= thr).astype(int)
        fp = ((a == 1) & (y == 0)).sum()
        fn = ((a == 0) & (y == 1)).sum()
        return (cfp * fp + cfn * fn) / len(y) * 1000.0

    # Low cost asymmetry: 4:1; high: 12:1
    cells = {
        ('low',  'stationary'):     dict(cfp=80, cfn=320, panel=H, y=y_h, label='Low (<5:1)', tag='Stationary\n(random-split valid)'),
        ('high', 'stationary'):     dict(cfp=30, cfn=360, panel=H, y=y_h, label='High (>=10:1)', tag='Stationary\n(random-split valid)'),
        ('low',  'non-stationary'): dict(cfp=80, cfn=320, panel=O, y=y_o, label='Low (<5:1)', tag='Non-stationary\n(distribution shift expected)'),
        ('high', 'non-stationary'): dict(cfp=30, cfn=360, panel=O, y=y_o, label='High (>=10:1)', tag='Non-stationary\n(distribution shift expected)'),
    }
    panel_scores_h = {
        'LLM / G1':  np.asarray(H['llm_g1']),
        'XGB':       np.asarray(H['xgb_strict_cal']),
        'LR / raw':  np.asarray(H['lr_raw_strict']),
        'Ensemble':  np.asarray(H['ensemble_strict']),
    }
    panel_scores_o = {
        'LLM / G1':  np.asarray(O['p_llm_oot']),
        'XGB':       np.asarray(O['p_xgb_oot']),
        'LR / raw':  np.asarray(O['p_lr_raw_oot']),
        'LR / priors': np.asarray(O['p_lr_priors_oot']),
    }
    arch_colors = {'LLM / G1': '#d62728', 'XGB': '#1f77b4', 'LR / raw': '#9467bd',
                   'Ensemble': '#17becf', 'LR / priors': '#7f7f7f', 'Flag-All': '#2ca02c'}
    # LLM inference cost per 1,000 shipments = $1.80 (actual billed; GPT-4o launch
    # pricing $5/$15 per MTok x the billed ~330/9-token envelope);
    # not recomputed from the visible prompt.
    LLM_INFER_1K = 1.80

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.2))
    grid_layout = {
        (0, 0): ('low',  'non-stationary'),
        (0, 1): ('high', 'non-stationary'),
        (1, 0): ('low',  'stationary'),
        (1, 1): ('high', 'stationary'),
    }
    for (r, c), key in grid_layout.items():
        ax = axes[r, c]
        cfg = cells[key]
        scores = panel_scores_h if cfg['panel'] is H else panel_scores_o
        thr = cfg['cfp'] / (cfg['cfp'] + cfg['cfn'])
        nb = {}
        fa = cfg['cfp'] * (cfg['y'] == 0).sum() / len(cfg['y']) * 1000.0
        for name, p in scores.items():
            cst = cost(p, cfg['y'], thr, cfg['cfp'], cfg['cfn'])
            # charge inference cost to the generative architecture
            if name == 'LLM / G1':
                cst = cst + LLM_INFER_1K
            nb[name] = fa - cst
        # Flag-All is an explicit eligible architecture (zero inference cost, net benefit 0)
        nb['Flag-All'] = 0.0
        # Winner = highest net benefit; ties (within $0.01/1k) resolve to Flag-All,
        # since a learned architecture action-equivalent to Flag-All is weakly dominated
        # once any positive inference cost is charged.
        best = max(nb, key=lambda k: nb[k])
        if nb[best] <= nb['Flag-All'] + 0.01:
            best = 'Flag-All'
        # color the cell by winner
        ax.set_facecolor(arch_colors[best] + '20')  # 20 alpha hex appended
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True); spine.set_edgecolor(arch_colors[best]); spine.set_linewidth(2.5)
        ax.text(0.5, 0.84, best, ha='center', va='center', fontsize=20,
                color=arch_colors[best], weight='bold', transform=ax.transAxes)
        ax.text(0.5, 0.68, rf'$\tau = {thr:.3f}$', ha='center', va='center', fontsize=13,
                color='#404040', style='italic', transform=ax.transAxes)
        ax.text(0.5, 0.52, f'Net benefit vs Flag-All:\n\\${nb[best]:+,.0f} / 1,000',
                ha='center', va='center', fontsize=13, color='#000', transform=ax.transAxes)
        ax.text(0.5, 0.22,
                f'Cost asymmetry: {cfg["label"]}\nDGP: {cfg["tag"]}\n$C_{{FP}}$ = \\${cfg["cfp"]:.0f}, $C_{{FN}}$ = \\${cfg["cfn"]:.0f}',
                ha='center', va='center', fontsize=11, color='#404040', transform=ax.transAxes)
    fig.suptitle('Deployment decision matrix: which architecture to deploy\n'
                 r'Cost asymmetry $\times$ data-generating process',
                 fontsize=13, weight='bold', y=1.005)
    fig.text(0.5, 0.005, 'Cost asymmetry  ->  Low ........ High',
             ha='center', fontsize=11, color='#404040')
    fig.text(0.005, 0.5, 'Data-generating process  ->  Non-stationary ... Stationary',
             va='center', rotation='vertical', fontsize=11, color='#404040')
    fig.subplots_adjust(left=0.055, right=0.985, top=0.90, bottom=0.06, wspace=0.06, hspace=0.06)
    save(fig, 'Figure M1.png', tight=False)


def fig_k2():
    # Figure K2: architecture-audit framework (schematic).
    fig, ax = plt.subplots(figsize=(8.8, 3.7)); ax.set_xlim(0, 12); ax.set_ylim(0, 5.5); ax.axis('off')
    blocks = [('Information\nstructure\n(signal residence)', 0.4, '#fde2a7'),
              ('Coverage\nstructure\n(entity-level support)', 3.3, '#b8e0d2'),
              ('Action\nstructure\n(cost asymmetry)', 6.2, '#f5b7b1'),
              ('Architecture\nchoice', 9.2, '#d6e4f0')]
    for lab, x, col in blocks:
        ax.add_patch(FancyBboxPatch((x, 1.4), 2.5, 2.4, boxstyle='round,pad=0.1', ec='#333', fc=col, lw=1.2))
        ax.text(x + 1.25, 2.6, lab, ha='center', va='center', fontsize=10.5)
    for x in [2.9, 5.8, 8.7]:
        ax.annotate('', xy=(x + 0.4, 2.6), xytext=(x, 2.6), arrowprops=dict(arrowstyle='->', color='#333', lw=1.5))
    ax.text(6, 4.6, 'Three state variables govern architecture choice.', ha='center', fontsize=11, style='italic')
    ax.text(6, 0.5, 'Architectures: (A) direct statistical  (B) prompted generative  '
            '(C) escalation  (D) rule-backed fallback', ha='center', fontsize=10, color='#333')
    save(fig, 'Figure K2.png', tight=False)


def fig_k3():
    # Figure K3: operational decision workflow (schematic).
    fig, ax = plt.subplots(figsize=(9.5, 2.8)); BOX_W, BOX_H, GAP = 1.6, 1.4, 0.8; PAD = 0.4
    centers = [PAD + BOX_W / 2 + i * (BOX_W + GAP) for i in range(5)]
    total_w = centers[-1] + BOX_W / 2 + PAD
    ax.set_xlim(0, total_w); ax.set_ylim(0, 3.6); ax.axis('off')
    stages = ['Shipment\nscheduled', 'Risk\nprediction',
              r'Action rule' + '\n' + r'$a_i=\mathbf{1}\{\hat p_i \geq p^*\}$',
              'Flag\nintervention', r'Realized' + '\n' + r'cancellation $Y_i$']
    for x_c, lab in zip(centers, stages):
        ax.add_patch(FancyBboxPatch((x_c - BOX_W / 2, 1.05), BOX_W, BOX_H,
                                    boxstyle='round,pad=0.06', ec='#1f4e79', fc='#d6e4f0', lw=1.3))
        ax.text(x_c, 1.75, lab, ha='center', va='center', fontsize=9.5)
    for i in range(len(centers) - 1):
        ax.annotate('', xy=(centers[i + 1] - BOX_W / 2 - 0.05, 1.75),
                    xytext=(centers[i] + BOX_W / 2 + 0.05, 1.75),
                    arrowprops=dict(arrowstyle='->', color='#1f4e79', lw=1.4))
    ax.text(total_w / 2, 0.45,
            r'Cost $=\sum_i \left[C_{FP}\mathbf{1}\{a_i{=}1, Y_i{=}0\} + C_{FN}\mathbf{1}\{a_i{=}0, Y_i{=}1\}\right]$',
            ha='center', fontsize=10, style='italic')
    ax.text(total_w / 2, 3.25, 'Operational decision workflow for freight cancellation management.',
            ha='center', fontsize=9.5, color='#333')
    save(fig, 'Figure K3.png', tight=False)


def main():
    t0 = time.time()
    print(f'[v8/05] MLWA_ROOT={ROOT}')
    print(f'[v8/05] figure font resolved to: {_FONT!r}')
    H, O = load()
    print(f'  holdout N={len(H["y_hold"]):,}  oot N={len(O["y_oot"]):,}')
    fig3(H); fig4(H); fig5(H); fig6(O); fig7(H); fig8(H); fig9(H); fig10(H); fig11(H, O)
    fig_k2(); fig_k3()
    print(f'[done] figures 1-7, K1-K3, M1 regenerated at 600 DPI in {FIG} ({time.time()-t0:.1f}s)')


if __name__ == '__main__':
    main()
