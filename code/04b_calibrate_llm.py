"""04b_calibrate_llm: post-hoc calibration of the prompted-LLM (G1) scores.

This script fits and applies three post-hoc calibrators to the
raw GPT-4o/G1 textual probabilities on the 15,000-shipment evaluation fold and
writes both the calibrated per-instance arrays and a machine-readable summary:

  isotonic  scikit-learn IsotonicRegression (out_of_bounds='clip')
  Platt     logistic regression on logit(p)                      (Platt 1999)
  Beta      logistic regression on [ln p, -ln(1-p)] with intercept (Kull 2017)

Why cross-fitting.  The classical comparators are calibrated on a dedicated
3,914-row calibration fold, but the frozen LLM was never queried on that fold
(scoring it would have required a second paid API pass over rows that are not
part of any reported result).  Fitting an LLM calibration map on the evaluation
fold and then scoring the same rows would be in-sample and would overstate the
calibrator.  We therefore use 5-fold *cross-fitted* calibration: the map applied
to each evaluation row is fitted only on the other four folds, so no row's
calibrated score uses its own label.  Section D of the Online Supplement states
this explicitly.

Reads   inputs/strict_parity_holdout_scores_v8.npz
Writes  inputs/llm_calibrated_holdout_scores.npz
        outputs/llm_calibration_summary.json
        tables/tableG1a_llm_calibration.csv
"""
import json
import os

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold

from mlwa_common import (INP, TAB, OUTD, P_STAR, LLM_INFER_1K, cost1k,
                         flag_all_1k, ece_equal_width, ece_quantile, dump_json)

EPS = 1e-6
SEED = 42
N_SPLITS = 5


# --------------------------------------------------------------- calibrators --
def _clip(p):
    return np.clip(np.asarray(p, float), EPS, 1 - EPS)


def fit_isotonic(p, y):
    m = IsotonicRegression(out_of_bounds='clip').fit(_clip(p), np.asarray(y))
    return lambda q: np.asarray(m.predict(_clip(q)), float)


def fit_platt(p, y):
    z = np.log(_clip(p) / (1 - _clip(p))).reshape(-1, 1)
    m = LogisticRegression(C=1e6, solver='lbfgs', max_iter=1000).fit(z, np.asarray(y))
    def apply(q):
        zz = np.log(_clip(q) / (1 - _clip(q))).reshape(-1, 1)
        return m.predict_proba(zz)[:, 1]
    apply.params = {'a': float(m.coef_[0][0]), 'b': float(m.intercept_[0])}
    return apply


def fit_beta(p, y):
    """Kull, Silva Filho & Flach (2017) three-parameter beta calibration."""
    q = _clip(p)
    Z = np.column_stack([np.log(q), -np.log(1 - q)])
    m = LogisticRegression(C=1e6, solver='lbfgs', max_iter=1000).fit(Z, np.asarray(y))
    def apply(r):
        rr = _clip(r)
        ZZ = np.column_stack([np.log(rr), -np.log(1 - rr)])
        return m.predict_proba(ZZ)[:, 1]
    apply.params = {'a': float(m.coef_[0][0]), 'b': float(m.coef_[0][1]),
                    'c': float(m.intercept_[0])}
    return apply


FITTERS = {'isotonic': fit_isotonic, 'platt': fit_platt, 'beta': fit_beta}


def cross_fitted(p, y, fitter, n_splits=N_SPLITS, seed=SEED):
    """Out-of-fold calibrated scores: each row is mapped by a model fitted
    without that row (and without its label)."""
    p, y = np.asarray(p, float), np.asarray(y)
    out = np.empty_like(p)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in skf.split(p.reshape(-1, 1), y):
        out[te] = fitter(p[tr], y[tr])(p[te])
    return out


# ------------------------------------------------------------------ reporting --
def row(name, p, y, fa, infer=LLM_INFER_1K, note=''):
    p = np.asarray(p, float)
    c = cost1k(p, y)
    return {
        'variant': name,
        'auc': round(float(roc_auc_score(y, p)), 6),
        'brier': round(float(brier_score_loss(y, p)), 6),
        'log_loss': round(float(log_loss(y, np.clip(p, EPS, 1 - EPS))), 4),
        'ece_equal_width_10': round(ece_equal_width(p, y), 4),
        'ece_quantile_10': round(ece_quantile(p, y), 4),
        'min_score': round(float(p.min()), 4),
        'max_score': round(float(p.max()), 4),
        'n_distinct': int(np.unique(np.round(p, 9)).size),
        'n_below_p_star': int((p < P_STAR).sum()),
        'share_below_p_star': round(float((p < P_STAR).mean()), 6),
        'flag_rate': round(float((p >= P_STAR).mean()), 6),
        'misclass_1k': round(c, 2),
        'total_1k': round(c + infer, 2),
        'vs_flag_all': round(c + infer - fa, 2),
        'note': note,
    }


def main():
    H = np.load(os.path.join(INP, 'strict_parity_holdout_scores_v8.npz'))
    y = np.asarray(H['y_hold'])
    g1 = np.asarray(H['llm_g1'], float)
    fa = flag_all_1k(y)

    naked_path = os.path.join(INP, 'gpt4o_raw_only_holdout_scores.json')
    naked = None
    if os.path.exists(naked_path):
        d = json.load(open(naked_path))
        naked = np.array([r['cancel_probability'] if isinstance(r, dict) else r
                          for r in d], float)

    # ---- primary: 5-fold cross-fitted maps on the evaluation fold ------------
    cal = {k: cross_fitted(g1, y, f) for k, f in FITTERS.items()}

    rows = [row('GPT-4o/G1 raw', g1, y, fa, note='raw textual lattice')]
    for k in ('isotonic', 'platt', 'beta'):
        rows.append(row(f'GPT-4o/G1 {k}', cal[k], y, fa,
                        note=f'{N_SPLITS}-fold cross-fitted on the evaluation fold'))
    if naked is not None:
        rows.append(row('GPT-4o/Naked raw', naked, y, fa, note='priors withheld'))
    np.savez_compressed(
        os.path.join(INP, 'llm_calibrated_holdout_scores.npz'),
        y_hold=y, g1_raw=g1,
        g1_isotonic=cal['isotonic'], g1_platt=cal['platt'], g1_beta=cal['beta'])

    # parameter values of the parametric maps refitted on the full evaluation
    # fold, reported for transparency only (never used to score the same rows)
    platt_full = fit_platt(g1, y)
    beta_full = fit_beta(g1, y)

    summary = {
        'n_evaluation': int(len(y)),
        'p_star': P_STAR,
        'flag_all_1k': round(fa, 2),
        'n_distinct_raw_g1': int(np.unique(np.round(g1, 9)).size),
        'cross_fitting': {'n_splits': N_SPLITS, 'seed': SEED,
                          'scheme': 'StratifiedKFold(shuffle=True)'},
        'max_distinct_per_map': int(np.unique(np.round(g1, 9)).size),
        'note_on_cardinality': (
            'Every calibrator is a function of the raw score alone, so a single '
            'fitted map cannot produce more distinct outputs than the '
            f'{int(np.unique(np.round(g1, 9)).size)} distinct raw G1 values. Cross-fitting '
            f'uses {N_SPLITS} maps, so the pooled output cardinality is bounded by '
            f'{N_SPLITS} x {int(np.unique(np.round(g1, 9)).size)}.'),
        'platt_params_full_fold': platt_full.params,
        'beta_params_full_fold': beta_full.params,
        'rows': rows,
    }
    dump_json(summary, 'llm_calibration_summary.json')

    import pandas as pd
    pd.DataFrame([{'Variant': r['variant'], 'AUC': f"{r['auc']:.3f}",
                   'Brier': f"{r['brier']:.3f}", 'Min': f"{r['min_score']:.4f}",
                   'Distinct': r['n_distinct'],
                   'Below p*': r['n_below_p_star'],
                   'Flag@p*': f"{r['flag_rate']*100:.2f}%",
                   'vs Flag-All': f"{r['vs_flag_all']:+.0f}"} for r in rows]
                 ).to_csv(os.path.join(TAB, 'tableG1a_llm_calibration.csv'), index=False)

    print(f'[04b] p*={P_STAR:.4f}  Flag-All=${fa:,.0f}/1k  raw G1 distinct='
          f"{summary['n_distinct_raw_g1']}")
    hdr = f"{'variant':<42}{'AUC':>7}{'Brier':>8}{'min':>8}{'#dist':>7}{'<p*':>7}{'flag%':>9}{'vsFA':>9}"
    print(hdr)
    for r in rows:
        print(f"{r['variant']:<42}{r['auc']:>7.3f}{r['brier']:>8.3f}{r['min_score']:>8.4f}"
              f"{r['n_distinct']:>7}{r['n_below_p_star']:>7}{r['flag_rate']*100:>8.2f}%"
              f"{r['vs_flag_all']:>+9.0f}")


if __name__ == '__main__':
    main()
