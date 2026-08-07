"""11_supplement_tables: recompute the Online Supplement tables that carry numbers.

  Table M1   deployment decision matrix, per-quadrant net benefit
  Table N2   fully time-disjoint chronological comparison
  Table N3   rolling-origin temporal robustness (GPT-4o numeric prompt)

Table G1a is written by 14_claude_audit.py, which needs the Claude arrays; Table N1
and Table N4 are written by 06_regen_tables.py and 10_binary_prompt_audit.py.

Reads   inputs/strict_parity_holdout_scores_v8.npz, strict_parity_oot_v8.npz
        inputs/llm_calibrated_holdout_scores.npz
        inputs/chrono_direct_scores.npz, chrono_eval_labels.json,
        inputs/gpt4o_g1_chrono_eval_scores.json, chrono_prep_manifest.json
        inputs/oot_depart_order.npy, inputs/oot_quartile_bounds.json
Writes  tables/tableM1_decision_matrix.csv
        tables/tableN2_time_disjoint.csv
        tables/tableN3_rolling_origin.csv
        outputs/supplement_tables.json
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss

from mlwa_common import (INP, TAB, OUTD, P_STAR, LLM_INFER_1K, cost1k,
                         flag_all_1k, usd, dump_json)


# ----------------------------------------------------------------- Table M1 --
def tableM1(H, O):
    y_h = np.asarray(H['y_hold']); y_o = np.asarray(O['y_oot'])
    hold = {'LLM/G1': np.asarray(H['llm_g1']), 'XGB': np.asarray(H['xgb_strict_cal']),
            'LR/raw': np.asarray(H['lr_raw_strict']), 'Ensemble': np.asarray(H['ensemble_strict'])}
    oot = {'LLM/G1': np.asarray(O['p_llm_oot']), 'XGB': np.asarray(O['p_xgb_oot']),
           'LR/raw': np.asarray(O['p_lr_raw_oot']), 'LR/priors': np.asarray(O['p_lr_priors_oot'])}
    quads = [('Non-stationary x Low (4:1)', 'OOT 67,938', oot, y_o, 80.0, 320.0),
             ('Non-stationary x High (12:1)', 'OOT 67,938', oot, y_o, 30.0, 360.0),
             ('Stationary x Low (4:1)', 'Holdout 15,000', hold, y_h, 80.0, 320.0),
             ('Stationary x High (12:1)', 'Holdout 15,000', hold, y_h, 30.0, 360.0)]
    rows, detail = [], []
    for name, fold, scores, y, cfp, cfn in quads:
        thr = cfp / (cfp + cfn)
        fa = float(cfp * (y == 0).sum() / len(y) * 1000.0)
        nb = {}
        for k, p in scores.items():
            c = cost1k(p, y, thr, cfp, cfn) + (LLM_INFER_1K if k == 'LLM/G1' else 0.0)
            nb[k] = fa - c
        nb['Flag-All'] = 0.0
        best = max(nb, key=lambda k: nb[k])
        if nb[best] <= 0.01:
            best = 'Flag-All'
        other = [k for k in scores if k not in ('LLM/G1', 'XGB', 'LR/raw')]
        rows.append({'Quadrant (DGP x asymmetry)': name, 'Fold': fold, 'p*': f'{thr:.3f}',
                     'Flag-All $/1k': usd(fa), 'LLM/G1': (f'{nb["LLM/G1"]:+,.0f}' if abs(nb['LLM/G1']) >= 1
                                 else f'{nb["LLM/G1"]:+.2f}'),
                     'XGB': f'{nb["XGB"]:+,.0f}', 'LR/raw': f'{nb["LR/raw"]:+,.0f}',
                     'Other': f'{other[0]} {nb[other[0]]:+,.0f}' if other else '—',
                     'Winner': f'{best} ({nb[best]:+,.0f})' if abs(nb[best]) >= 1
                               else f'{best} ({nb[best]:+.2f})'})
        detail.append({'quadrant': name, 'p_star': thr, 'flag_all_1k': fa,
                       'net_benefit': {k: round(v, 2) for k, v in nb.items()}, 'winner': best})
    pd.DataFrame(rows).to_csv(os.path.join(TAB, 'tableM1_decision_matrix.csv'), index=False)
    print('  -> tableM1_decision_matrix.csv')
    return detail


# ----------------------------------------------------------------- Table N2 --
def tableN2():
    need = ['chrono_direct_scores.npz', 'chrono_eval_labels.json',
            'gpt4o_g1_chrono_eval_scores.json', 'chrono_prep_manifest.json']
    if not all(os.path.exists(os.path.join(INP, f)) for f in need):
        print('  (skipping Table N2: chronological artefacts absent)')
        return None
    man = json.load(open(os.path.join(INP, 'chrono_prep_manifest.json')))
    y = np.array(json.load(open(os.path.join(INP, 'chrono_eval_labels.json'))), int)
    S = np.load(os.path.join(INP, 'chrono_direct_scores.npz'))
    g = json.load(open(os.path.join(INP, 'gpt4o_g1_chrono_eval_scores.json')))
    p_llm = np.array([r['cancel_probability'] for r in g], float)
    fa = flag_all_1k(y)
    label = {'lr_raw': 'LR/raw', 'lr_priors': 'LR/priors', 'lr_full': 'LR/full',
             'xgb': 'XGBoost', 'lgb': 'LightGBM', 'ensemble': 'XGB+LGB+LR ensemble'}
    arch = [('LLM/G1', p_llm, LLM_INFER_1K)]
    for k in S.files:
        if k in label and len(S[k]) == len(y):
            arch.append((label[k], np.asarray(S[k], float), 0.0))
    rows, detail = [], []
    for name, p, infer in arch:
        c = cost1k(p, y)
        rows.append({'Architecture': name, 'AUC': f'{roc_auc_score(y, p):.3f}',
                     'Min prob': f'{p.min():.3f}',
                     'Flag rate': f'{(p >= P_STAR).mean() * 100:.1f}%',
                     'vs Flag-All': (f'{c + infer - fa:+,.0f}' if abs(c + infer - fa) >= 1
                                     else f'+{c + infer - fa:.2f}')})
        detail.append({'architecture': name, 'auc': float(roc_auc_score(y, p)),
                       'min_p': float(p.min()), 'flag_rate': float((p >= P_STAR).mean()),
                       'cost_1k': c, 'vs_flag_all': c + infer - fa})
    rows.sort(key=lambda r: -float(r['AUC']))
    pd.DataFrame(rows).to_csv(os.path.join(TAB, 'tableN2_time_disjoint.csv'), index=False)
    print(f'  -> tableN2_time_disjoint.csv (Flag-All=${fa:,.0f}/1k, n={len(y):,})')
    return {'manifest': man, 'flag_all_1k': fa, 'n': int(len(y)), 'rows': detail}


# ----------------------------------------------------------------- Table N3 --
def tableN3(O):
    """Rolling-origin windows over the full G1 out-of-time window (numeric prompt).

    Uses the complete 70,919-shipment G1 out-of-time window (labels, departure
    dates, and GPT-4o numeric scores).  The vs-Flag-All column is the
    misclassification-cost difference only; the constant per-1,000 inference cost
    is reported once in Table N1 and not re-added here.
    """
    y = np.load(os.path.join(INP, 'oot_g1_labels.npy')).astype(int)
    p = np.load(os.path.join(INP, 'oot_g1_scores.npy')).astype(float)
    dates = np.load(os.path.join(INP, 'oot_g1_dates.npy'))
    base = np.datetime64('2021-04-30')
    day = ((dates.astype('datetime64[D]') - base) / np.timedelta64(1, 'D')).astype(int)
    windows = [(0, 28), (30, 58), (45, 73), (61, 89)]   # 28-day rolling windows (inclusive)
    rows, detail = [], []
    for a, b in windows:
        pos = np.flatnonzero((day >= a) & (day <= b))
        yy, pp = y[pos], p[pos]
        fa = flag_all_1k(yy)
        c = cost1k(pp, yy)
        w0 = str(base + np.timedelta64(a, 'D')); w1 = str(base + np.timedelta64(b, 'D'))
        rows.append({'Train ends': w0, 'Test window': f'to {w1}', 'N': f'{len(pos):,}',
                     'GPT-4o AUC': f'{roc_auc_score(yy, pp):.3f}',
                     'Flag rate': f'{(pp >= P_STAR).mean() * 100:.0f}%',
                     'vs Flag-All': (f'{c - fa:+,.0f}' if abs(c - fa) >= 1 else '+0')})
        detail.append({'window': [w0, w1], 'n': int(len(pos)),
                       'auc': float(roc_auc_score(yy, pp)),
                       'flag_rate': float((pp >= P_STAR).mean()), 'vs_flag_all': float(c - fa)})
    pd.DataFrame(rows).to_csv(os.path.join(TAB, 'tableN3_rolling_origin.csv'), index=False)
    print('  -> tableN3_rolling_origin.csv')
    return {'windows': windows, 'rows': detail}


def main():
    H = np.load(os.path.join(INP, 'strict_parity_holdout_scores_v8.npz'))
    O = np.load(os.path.join(INP, 'strict_parity_oot_v8.npz'))
    g1a = {'written_by': 'code/14_claude_audit.py',
           'csv': 'tables/tableG1a_provider_robustness.csv',
           'reason': 'Table G1a carries both providers, so it is built in the stage '
                     'that loads the Claude arrays and runs after this one.'}
    m1 = tableM1(H, O)
    n2 = tableN2()
    n3 = tableN3(O)
    dump_json({'G1a': g1a, 'M1': m1, 'N2': n2, 'N3': n3}, 'supplement_tables.json')


if __name__ == '__main__':
    main()
