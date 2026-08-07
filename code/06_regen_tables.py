"""06_regen_tables: build main-text Tables 3, 5, 6, 7, 8 and supplement D1, E1, F1.

This script builds the main-text and supplement tables.

  Table 6  The routed subset is the carrier-history gate the paper
                  describes - shipments whose carrier appears fewer than K times
                  in the training fold - and the table contrasts Architecture (C)
                  generative escalation against Architecture (D) rule-backed
                  fallback on the *same* gate, with the calibrated XGBoost
                  handling the well-covered complement in both.  

  Table 7  Precision@K is reported three ways - deterministic (stable
                  descending sort), expected under uniform random tie-breaking,
                  and the mean with a 95% interval over 1,000 random tie-break
                  seeds - together with the number of strictly-above-threshold
                  instances, the tie-bin size and the tie-bin base rate, so the
                  corrected Proposition 3 identity
                      E[P@K] = (TP_> + (K - m_>) * rho_B) / K
                  can be checked directly from the table.

  Table 8  The out-of-time fold is sorted by scheduled-departure
                  timestamp before the quartile split, so the four groups are
                  genuinely chronological. The paired
                  bootstrap uses B = 1,000 replicates. 

  ECE            Both the equal-width and the quantile-binned expected
                  calibration error are written out, and the manuscript reports
                  the equal-width figure explicitly.

Reads   inputs/strict_parity_holdout_scores_v8.npz
        inputs/strict_parity_oot_v8.npz
        inputs/hold_carrier_train_count.npy
        inputs/oot_depart_order.npy, inputs/oot_quartile_bounds.json
Writes  tables/*.csv, tables/*.json
"""
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

from mlwa_common import (INP, TAB, P_STAR, C_FP, C_FN, LLM_INFER_1K, cost1k,
                         cost1k_actions, flag_all_1k, flag_none_1k, action,
                         ece_equal_width, ece_quantile, paired_auc_gap_ci,
                         bootstrap_index_matrix, usd, pct, dump_json)

B_MAIN = 2000        # paired-bootstrap replicates for the Table 3 AUC gaps
B_QUARTILE = 1000    # paired-bootstrap replicates per out-of-time quartile
TIE_SEEDS = 1000     # random tie-break replications for Table 7
EQUIV_BAND = 0.02


def load():
    h = os.path.join(INP, 'strict_parity_holdout_scores_v8.npz')
    o = os.path.join(INP, 'strict_parity_oot_v8.npz')
    for p in (h, o):
        if not os.path.exists(p):
            raise SystemExit(f'[fatal] missing {p}')
    return np.load(h), np.load(o)


# =========================================================================
# Table 3 - master architecture comparison
# =========================================================================
def table3(H):
    y = np.asarray(H['y_hold']); N = len(y)
    fa, fn_c = flag_all_1k(y), flag_none_1k(y)
    arch = [
        ('LR/raw (strict, fair)',       np.asarray(H['lr_raw_strict']),   0.0),
        ('LR/priors (strict, fair)',    np.asarray(H['lr_priors']),       0.0),
        ('LR/full (strict, fair)',      np.asarray(H['lr_full_strict']),  0.0),
        ('XGB/strict (cal)',            np.asarray(H['xgb_strict_cal']),  0.0),
        ('LGB/strict (cal)',            np.asarray(H['lgb_strict_cal']),  0.0),
        ('XGB+LGB+LR/raw ensemble (strict)', np.asarray(H['ensemble_strict']), 0.0),
        ('LLM/G1',                      np.asarray(H['llm_g1']),          LLM_INFER_1K),
    ]
    rows = []
    for name, p, infer in arch:
        mis = cost1k(p, y); tot = mis + infer
        rows.append({'architecture': name,
                     'auc': f'{roc_auc_score(y, p):.3f}',
                     'brier': f'{brier_score_loss(y, p):.3f}',
                     'flag_pct': pct((p >= P_STAR).mean(), 1),
                     'misclass_1k': usd(mis), 'infer_1k': f'${infer:.2f}',
                     'total_arch_1k': usd(tot),
                     'vs_flag_all': (usd(tot - fa, sign=True) if abs(tot - fa) >= 1
                                     else f'+${tot - fa:.2f}')})
    rows.append({'architecture': 'Flag-All', 'auc': '—', 'brier': '—', 'flag_pct': '100.0%',
                 'misclass_1k': usd(fa), 'infer_1k': '$0.00', 'total_arch_1k': usd(fa),
                 'vs_flag_all': '$0'})
    rows.append({'architecture': 'Flag-None', 'auc': '—', 'brier': '—', 'flag_pct': '0.0%',
                 'misclass_1k': usd(fn_c), 'infer_1k': '$0.00', 'total_arch_1k': usd(fn_c),
                 'vs_flag_all': usd(fn_c - fa, sign=True)})
    pd.DataFrame(rows).to_csv(os.path.join(TAB, 'table3_master_comparison.csv'), index=False)
    dump_json({'N': int(N), 'base_rate': float(y.mean()), 'p_star': P_STAR,
               'C_FP': C_FP, 'C_FN': C_FN, 'fa_cost_1k': fa, 'fn_cost_1k': fn_c,
               'llm_infer_1k': LLM_INFER_1K,
               'llm_vs_flag_all_exact': cost1k(np.asarray(H['llm_g1']), y) + LLM_INFER_1K - fa},
              'table3_meta.json', TAB)
    print(f'  -> table3_master_comparison.csv (p*={P_STAR:.4f}, Flag-All=${fa:,.0f}/1k)')


def table3_auc_ci(H):
    y = np.asarray(H['y_hold'])
    llm = np.asarray(H['llm_g1'])
    out = {}
    for label, comp in [('LLM_minus_XGB', np.asarray(H['xgb_strict_cal'])),
                        ('LLM_minus_LGB', np.asarray(H['lgb_strict_cal']))]:
        pt, lo, hi = paired_auc_gap_ci(y, llm, comp, B=B_MAIN, seed=12345)
        out[label] = {'point': pt, 'lo': lo, 'hi': hi,
                      'within_band': bool(lo >= -EQUIV_BAND and hi <= EQUIV_BAND)}
    dump_json(out, 'table3_auc_ci.json', TAB)
    print(f"  -> table3_auc_ci.json  XGB {out['LLM_minus_XGB']['point']:+.3f} "
          f"[{out['LLM_minus_XGB']['lo']:+.3f}, {out['LLM_minus_XGB']['hi']:+.3f}] | "
          f"LGB {out['LLM_minus_LGB']['point']:+.3f} "
          f"[{out['LLM_minus_LGB']['lo']:+.3f}, {out['LLM_minus_LGB']['hi']:+.3f}]")


# =========================================================================
# Table 5 / F1 - cost-ratio sweep
# =========================================================================
def _sweep_scores(H):
    return {'LLM/G1': np.asarray(H['llm_g1']),
            'XGB strict': np.asarray(H['xgb_strict_cal']),
            'LGB strict': np.asarray(H['lgb_strict_cal']),
            'LR/raw': np.asarray(H['lr_raw_strict']),
            'Ensemble': np.asarray(H['ensemble_strict']),
            'LR/full': np.asarray(H['lr_full_strict'])}


def table5(H):
    y = np.asarray(H['y_hold']); fa = flag_all_1k(y)
    rows = []
    for r in [4, 6, 10, 14, 20, 25]:
        ps = 1.0 / (1.0 + r)
        row = {'ratio': f'{r}:1' + ('→' if r == 10 else ''), 'p*': f'{ps:.3f}',
               'Flag-All': usd(fa)}
        for name, p in _sweep_scores(H).items():
            row[name] = usd(cost1k(p, y, ps))
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(TAB, 'table5_cost_ratio_sweep.csv'), index=False)
    print('  -> table5_cost_ratio_sweep.csv')


def tableF1(H):
    y = np.asarray(H['y_hold'])
    scores = {'LR/raw': np.asarray(H['lr_raw_strict']),
              'LR/priors': np.asarray(H['lr_priors']),
              'XGB strict': np.asarray(H['xgb_strict_cal']),
              'LGB strict': np.asarray(H['lgb_strict_cal']),
              'LLM G1': np.asarray(H['llm_g1'])}
    rows = []
    for r in [4, 6, 10, 14, 20, 25]:
        ps = 1.0 / (1.0 + r)
        row = {'ratio': f'{r}:1', 'p*': f'{ps:.3f}'}
        for name, p in scores.items():
            fr = (p >= ps).mean()
            row[name] = f'{fr:.4f}' if 0.9990 < fr < 1.0 else f'{fr:.3f}'
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(TAB, 'tableF1_flag_rate_sweep.csv'), index=False)
    print('  -> tableF1_flag_rate_sweep.csv')


# =========================================================================
# Table 6 - sparse-coverage routing on the CARRIER-HISTORY gate
# =========================================================================
def table6(H):
    """Architecture (C) generative escalation vs Architecture (D) rule-backed
    fallback on the carrier-history gate.

    Gate: a shipment is *routed* when its carrier appears fewer than K times in
    the 266,915-shipment training fold, and *covered* otherwise.  Both
    architectures score the covered complement with the calibrated XGBoost; they
    differ only on the routed subset, where (C) applies the threshold rule to the
    LLM's score and (D) flags unconditionally without querying the LLM.
    """
    y = np.asarray(H['y_hold']); N = len(y)
    p_llm = np.asarray(H['llm_g1'])
    p_xgb = np.asarray(H['xgb_strict_cal'])
    cnt = np.load(os.path.join(INP, 'hold_carrier_train_count.npy'))

    a_xgb = action(p_xgb)
    a_llm = action(p_llm)
    fa = flag_all_1k(y)
    xgb_cost = cost1k(p_xgb, y)
    api_per_call = LLM_INFER_1K / 1000.0

    idx = bootstrap_index_matrix(N, 1000, seed=42)

    rows, detail = [], []
    for K in [0, 10, 25, 50, 100, 250, 500, 1000]:
        routed = cnt < K
        n_routed = int(routed.sum())

        a_esc = a_xgb.copy(); a_esc[routed] = a_llm[routed]        # (C)
        a_fb = a_xgb.copy(); a_fb[routed] = 1                       # (D)

        c_esc = cost1k_actions(a_esc, y)
        c_fb = cost1k_actions(a_fb, y)
        api_1k = api_per_call * n_routed / N * 1000.0
        equiv = (float((a_esc[routed] == a_fb[routed]).mean()) if n_routed else float('nan'))
        min_routed = float(p_llm[routed].min()) if n_routed else float('nan')

        boot = np.array([cost1k_actions(a_fb[j], y[j]) for j in idx])
        lo, hi = np.percentile(boot, [2.5, 97.5])

        rows.append({
            'K': K, 'Routed': n_routed,
            'Min LLM p on routed': '—' if not n_routed else f'{min_routed:.3f}',
            'Action-equiv.': '—' if not n_routed else f'{equiv*100:.1f}%',
            'Escalation (C) / 1k': f'${c_esc + api_1k:,.2f}',
            'Fallback (D) / 1k': f'${c_fb:,.2f} [{lo:,.0f}, {hi:,.0f}]',
            'Escalation premium (C - D)': f'${api_1k:,.2f}',
            'vs Flag-All': usd(c_fb - fa, sign=True) if abs(c_fb - fa) >= 1 else '$0',
        })
        detail.append({'K': K, 'n_routed': n_routed,
                       'min_llm_on_routed': min_routed,
                       'action_equivalence_share': equiv,
                       'escalation_misclass_1k': c_esc, 'fallback_misclass_1k': c_fb,
                       'api_1k': api_1k,
                       'escalation_total_1k': c_esc + api_1k,
                       'fallback_ci95': [float(lo), float(hi)],
                       'xgb_only_1k': xgb_cost, 'flag_all_1k': fa})

    pd.DataFrame(rows).to_csv(os.path.join(TAB, 'table6_coverage_routing.csv'), index=False)
    dump_json({'gate': 'carrier training-fold frequency < K',
               'note': ('Both architectures score the covered complement with the '
                        'calibrated XGBoost; they differ only on the routed subset.'),
               'rows': detail}, 'table6_routing_detail.json', TAB)
    print(f'  -> table6_coverage_routing.csv (carrier-history gate; routed '
          f"{[d['n_routed'] for d in detail]})")


# =========================================================================
# Table 7 - strict Top-K audit with explicit tie handling
# =========================================================================
def topk_stats(p, y, K, seeds=TIE_SEEDS, rng_seed=7):
    p = np.asarray(p, float); y = np.asarray(y)
    thr = np.sort(p)[::-1][K - 1]                  # K-th order statistic
    above = p > thr
    tie = p == thr
    m_above = int(above.sum())
    n_tie = int(tie.sum())
    need = K - m_above                             # drawn from the tie bin
    tp_above = int(y[above].sum())
    rho = float(y[tie].mean()) if n_tie else float('nan')

    # deterministic tie-break: stable descending sort (ties broken by row order)
    order = np.argsort(-p, kind='stable')
    p_det = float(y[order[:K]].mean())

    # expected precision under uniform random tie-breaking (Proposition 3)
    p_exp = (tp_above + need * rho) / K if n_tie else tp_above / K

    # empirical distribution over random tie-break seeds
    rng = np.random.default_rng(rng_seed)
    tie_idx = np.flatnonzero(tie)
    y_tie = y[tie_idx]
    if need > 0 and n_tie > 0:
        draws = np.empty(seeds)
        for s in range(seeds):
            pick = rng.choice(n_tie, size=need, replace=False)
            draws[s] = (tp_above + y_tie[pick].sum()) / K
        lo, hi = np.percentile(draws, [2.5, 97.5])
        mean = float(draws.mean())
    else:
        mean, lo, hi = p_det, p_det, p_det
    return {'threshold': float(thr), 'm_above': m_above, 'tp_above': tp_above,
            'tie_bin_size': n_tie, 'tie_bin_base_rate': rho, 'n_from_tie_bin': int(need),
            'p_at_k_deterministic': p_det, 'p_at_k_expected': float(p_exp),
            'p_at_k_random_mean': mean, 'p_at_k_random_lo': float(lo),
            'p_at_k_random_hi': float(hi)}


def table7(H, K=500):
    y = np.asarray(H['y_hold']); N = len(y)
    arch = [('XGB strict cal', np.asarray(H['xgb_strict_cal']), 'continuous'),
            ('LGB strict cal', np.asarray(H['lgb_strict_cal']), 'continuous'),
            ('Ensemble strict', np.asarray(H['ensemble_strict']), 'continuous'),
            ('LR/raw (strict)', np.asarray(H['lr_raw_strict']), 'continuous'),
            ('LLM/G1', np.asarray(H['llm_g1']), 'discrete lattice')]
    rows, detail = [], []
    for name, p, support in arch:
        st = topk_stats(p, y, K)
        order = np.argsort(-p, kind='stable')
        a = np.zeros(N, dtype=int); a[order[:K]] = 1
        cost = cost1k_actions(a, y)
        tp = int(y[order[:K]].sum())
        rows.append({'architecture': name, 'score_support': support,
                     'P@500 (deterministic)': f"{st['p_at_k_deterministic']:.3f}",
                     'P@500 (expected)': f"{st['p_at_k_expected']:.3f}",
                     'P@500 (random ties, mean [95%])':
                         f"{st['p_at_k_random_mean']:.3f} "
                         f"[{st['p_at_k_random_lo']:.3f}, {st['p_at_k_random_hi']:.3f}]",
                     'TP@500': tp, 'FP@500': K - tp,
                     'Strictly above': st['m_above'],
                     'Tie bin': st['tie_bin_size'],
                     'Tie-bin rate': f"{st['tie_bin_base_rate']:.3f}",
                     'Cost@500 / 1k': usd(cost)})
        detail.append({'architecture': name, 'K': K, 'cost_1k': cost, **st})
    pd.DataFrame(rows).to_csv(os.path.join(TAB, 'table7_topk_audit.csv'), index=False)
    dump_json({'K': K, 'tie_break_seeds': TIE_SEEDS,
               'identity': 'E[P@K] = (TP_above + (K - m_above) * rho_B) / K',
               'rows': detail}, 'table7_topk_detail.json', TAB)
    print(f'  -> table7_topk_audit.csv (K={K}; deterministic + {TIE_SEEDS}-seed random ties)')


# =========================================================================
# Table 8 - out-of-time comparison by DATE-SORTED chronological quartile
# =========================================================================
def table8(O):
    y_o = np.asarray(O['y_oot']); n = len(y_o)
    order = np.load(os.path.join(INP, 'oot_depart_order.npy'))   # earliest first
    bounds = json.load(open(os.path.join(INP, 'oot_quartile_bounds.json')))
    assert len(order) == n, 'chronological order array does not match the OOT fold'

    scr = {'LLM/G1': np.asarray(O['p_llm_oot']),
           'LR/raw': np.asarray(O['p_lr_raw_oot']),
           'XGB cal': np.asarray(O['p_xgb_oot']),
           'LR/priors': np.asarray(O['p_lr_priors_oot'])}

    q = n // 4
    slices = [order[i * q:((i + 1) * q if i < 3 else n)] for i in range(4)]

    rows, detail = [], []
    for qi, pos in enumerate(slices):
        y_q = y_o[pos]
        p_llm = scr['LLM/G1'][pos]
        auc_llm = roc_auc_score(y_q, p_llm)
        idx = bootstrap_index_matrix(len(y_q), B_QUARTILE, seed=42 + qi)
        for name, p_full in scr.items():
            p_q = p_full[pos]
            auc = roc_auc_score(y_q, p_q)
            flg = float((p_q >= P_STAR).mean())
            cst = cost1k(p_q, y_q)
            if name == 'LLM/G1':
                disp, d, lo, hi = '—', float('nan'), float('nan'), float('nan')
            else:
                boot = np.empty(B_QUARTILE)
                for j in range(B_QUARTILE):
                    jj = idx[j]; yy = y_q[jj]
                    boot[j] = (np.nan if yy.min() == yy.max()
                               else roc_auc_score(yy, p_q[jj]) - roc_auc_score(yy, p_llm[jj]))
                d = auc - auc_llm
                lo, hi = np.nanpercentile(boot, [2.5, 97.5])
                disp = f"{'+' if d >= 0 else '-'}{abs(d):.3f} [{lo:+.3f}, {hi:+.3f}]"
            rows.append({'quartile': f'Q{qi+1}', 'architecture': name,
                         'auc': f'{auc:.3f}', 'delta_vs_llm': disp,
                         'flag': f'{flg:.3f}', 'cost_1k': usd(cst)})
            detail.append({'quartile': f'Q{qi+1}', 'n': int(len(y_q)),
                           'date_start': bounds[qi]['start'], 'date_end': bounds[qi]['end'],
                           'cancel_rate': bounds[qi]['cancel_rate'],
                           'architecture': name, 'auc': float(auc),
                           'delta_vs_llm': float(d), 'ci_lo': float(lo), 'ci_hi': float(hi),
                           'flag_rate': flg, 'cost_1k': cst,
                           'flag_all_1k': flag_all_1k(y_q)})
    pd.DataFrame(rows).to_csv(os.path.join(TAB, 'table8_oot_quartile.csv'), index=False)
    dump_json({'ordering': 'rows sorted by scheduled-departure timestamp before splitting',
               'B_bootstrap': B_QUARTILE, 'quartile_bounds': bounds, 'rows': detail},
              'table8_oot_detail.json', TAB)
    print(f'  -> table8_oot_quartile.csv (date-sorted quartiles, B={B_QUARTILE})')


def tableN1_pooled(O):
    """Pooled out-of-time comparison over the full 67,938-shipment fold."""
    y = np.asarray(O['y_oot']); fa = flag_all_1k(y)
    arch = [('LLM/G1', np.asarray(O['p_llm_oot']), LLM_INFER_1K),
            ('LR/raw', np.asarray(O['p_lr_raw_oot']), 0.0),
            ('LR/priors', np.asarray(O['p_lr_priors_oot']), 0.0),
            ('XGBoost (cal)', np.asarray(O['p_xgb_oot']), 0.0),
            ('LightGBM (cal)', np.asarray(O['p_lgb_oot']), 0.0),
            ('XGB+LGB+LR ensemble', np.asarray(O['p_ens_oot']), 0.0),
            ('LR/full', np.asarray(O['p_lr_full_oot']), 0.0)]
    rows = []
    for name, p, infer in arch:
        c = cost1k(p, y)
        rows.append({'architecture': name, 'auc': f'{roc_auc_score(y, p):.3f}',
                     'flag_rate': pct((p >= P_STAR).mean(), 1),
                     'cost_1k': usd(c + infer),
                     'vs_flag_all': (usd(c + infer - fa, sign=True)
                                     if abs(c + infer - fa) >= 1
                                     else f'+${c + infer - fa:.2f}')})
    rows.append({'architecture': 'Flag-All', 'auc': '—', 'flag_rate': '100.0%',
                 'cost_1k': usd(fa), 'vs_flag_all': '$0'})
    pd.DataFrame(rows).to_csv(os.path.join(TAB, 'tableN1_pooled_oot.csv'), index=False)
    print(f'  -> tableN1_pooled_oot.csv (Flag-All=${fa:,.0f}/1k)')


# =========================================================================
# Supplement D1 / E1
# =========================================================================
def tableD1(H):
    y = np.asarray(H['y_hold'])
    arch = [('LR/raw (strict, fair)', H['lr_raw_strict'], 'Highest AUC direct learner'),
            ('LR/priors (strict, fair)', H['lr_priors'], 'EB priors only; bounded score support'),
            ('LR/full (strict, fair)', H['lr_full_strict'], 'Hashed cat + num + priors'),
            ('XGB strict cal', H['xgb_strict_cal'], 'Isotonic on calibration fold'),
            ('LGB strict cal', H['lgb_strict_cal'], 'Isotonic on calibration fold'),
            ('Ensemble strict', H['ensemble_strict'], 'Mean of XGB + LGB + LR/raw'),
            ('LLM/G1 (raw)', H['llm_g1'], 'Discrete textual lattice')]
    rows = []
    for name, p, note in arch:
        p = np.asarray(p, float)
        rows.append({'architecture': name,
                     'log_loss': f'{log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)):.3f}',
                     'ece_10_equal_width': f'{ece_equal_width(p, y):.3f}',
                     'ece_10_quantile': f'{ece_quantile(p, y):.3f}',
                     'brier': f'{brier_score_loss(y, p):.3f}', 'notes': note})
    pd.DataFrame(rows).to_csv(os.path.join(TAB, 'tableD1_calibration_quality.csv'), index=False)
    print('  -> tableD1_calibration_quality.csv (equal-width and quantile ECE)')


def tableE1(H):
    g1 = np.asarray(H['llm_g1'])
    rows = []
    def sup(name, p):
        mn = float(p.min()); k = int((p == mn).sum())
        return {'Prompt': name, 'Distinct values': int(np.unique(p).size),
                'Min output': f'{mn:.3f}',
                'Share at minimum': f'{k / len(p) * 100:.2f}% ({k:,} / {len(p):,})'}
    rows.append(sup('G1 (raw + priors)', g1))
    nk = os.path.join(INP, 'gpt4o_raw_only_holdout_scores.json')
    if os.path.exists(nk):
        d = json.load(open(nk))
        naked = np.array([r['cancel_probability'] if isinstance(r, dict) else r for r in d])
        rows.append(sup('Naked (raw only)', naked))
    pd.DataFrame(rows).to_csv(os.path.join(TAB, 'tableE1_support.csv'), index=False)
    print('  -> tableE1_support.csv')


def main():
    t0 = time.time()
    H, O = load()
    print(f'[06] holdout N={len(H["y_hold"]):,}  oot N={len(O["y_oot"]):,}')
    table3(H); table3_auc_ci(H); table5(H); table6(H); table7(H)
    table8(O); tableN1_pooled(O); tableD1(H); tableF1(H); tableE1(H)
    print(f'[done] tables written to {TAB} ({time.time() - t0:.1f}s)')


if __name__ == '__main__':
    main()
