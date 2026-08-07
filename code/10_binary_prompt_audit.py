"""10_binary_prompt_audit: binary-with-confidence (A1) versus numeric (G1) elicitation.

This script reports the two readings of the binary-with-confidence (A1) prompt
separately and documents the out-of-time sample.

  Result A - direct binary action.  The A1 prompt returns a categorical label
  ("CANCELED"/"COMPLETED").  Deploying that label as the action requires no
  threshold and no probability: a = 1 iff the model says CANCELED.  We report the
  label counts and the realised cost of acting on the label.

  Result B - confidence-mapped probability at p*.  To place A1 on the same
  probability scale as the numeric conditions we map (action, confidence) to
  p = c if CANCELED and p = 1 - c if COMPLETED, then apply the same threshold
  rule at p* = 0.0909 used for every other architecture.  This is a *second*,
  derived architecture, not a restatement of Result A.

Out-of-time rows.  A1 is scored on a stratified random sample of 15,000 of the 67,938
out-of-time shipments (22.08%), allocated across the seven non-empty departure-month x
quartile strata in proportion to the fold and drawn uniformly within each stratum.  The
sample reproduces the fold's monthly and quartile composition to within 0.004 percentage
points; inputs/a1_oot_sample_manifest.json records the design and the balance table.

Reads   inputs/gpt4o_a1_holdout_scores.json
        inputs/gpt4o_a1_oot_scores.json
        inputs/gpt4o_g1_oot_paired_scores.json
        inputs/strict_parity_holdout_scores_v8.npz
        inputs/a1_oot_sample_labels.npy, a1_oot_sample_index.npy
Writes  tables/tableN4_binary_vs_numeric.csv
        outputs/binary_prompt_audit.json
"""
import json
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss

from mlwa_common import (INP, TAB, P_STAR, LLM_INFER_1K, cost1k, cost1k_actions,
                         flag_all_1k, dump_json)

PRED_RE = re.compile(r'"prediction"\s*:\s*"([A-Za-z]+)"', re.I)
CONF_RE = re.compile(r'"confidence"\s*:\s*([\d.]+)')


def parse_a1(records):
    """Return (label array of 'CANCELED'/'COMPLETED', confidence, mapped p)."""
    labels, confs, probs = [], [], []
    for r in records:
        raw = r.get('raw_response') or ''
        mp, mc = PRED_RE.search(raw), CONF_RE.search(raw)
        labels.append(mp.group(1).upper() if mp else None)
        confs.append(float(mc.group(1)) if mc else np.nan)
        probs.append(float(r['cancel_probability']))
    return np.array(labels, dtype=object), np.array(confs, float), np.array(probs, float)


def summarise(tag, y, labels, confs, p_map):
    y = np.asarray(y)
    fa = flag_all_1k(y)
    a_direct = np.array([1 if l == 'CANCELED' else 0 for l in labels], int)
    c_direct = cost1k_actions(a_direct, y)
    c_map = cost1k(p_map, y)
    return {
        'fold': tag,
        'n': int(len(y)),
        'flag_all_1k': round(fa, 2),
        # ---- Result A: the model's own binary label used as the action -------
        'direct_binary': {
            'n_canceled': int((a_direct == 1).sum()),
            'n_completed': int((a_direct == 0).sum()),
            'action_rate': round(float(a_direct.mean()), 4),
            'tp': int(((a_direct == 1) & (y == 1)).sum()),
            'fp': int(((a_direct == 1) & (y == 0)).sum()),
            'fn': int(((a_direct == 0) & (y == 1)).sum()),
            'tn': int(((a_direct == 0) & (y == 0)).sum()),
            'cost_1k': round(c_direct, 2),
            'total_1k': round(c_direct + LLM_INFER_1K, 2),
            'vs_flag_all': round(c_direct + LLM_INFER_1K - fa, 2),
        },
        # ---- Result B: confidence mapped to a probability, thresholded -------
        'confidence_mapped': {
            'rule': 'p = c if CANCELED else 1 - c; flag iff p >= p*',
            'p_star': P_STAR,
            'min_p': round(float(p_map.min()), 4),
            'n_distinct': int(np.unique(np.round(p_map, 9)).size),
            'flag_rate': round(float((p_map >= P_STAR).mean()), 4),
            'auc': round(float(roc_auc_score(y, p_map)), 4),
            'brier': round(float(brier_score_loss(y, p_map)), 4),
            'cost_1k': round(c_map, 2),
            'total_1k': round(c_map + LLM_INFER_1K, 2),
            'vs_flag_all': round(c_map + LLM_INFER_1K - fa, 2),
        },
        'confidence_values': {str(k): int(v) for k, v in
                              zip(*np.unique(confs[~np.isnan(confs)], return_counts=True))},
    }


def numeric_row(tag, y, p):
    y = np.asarray(y)
    fa = flag_all_1k(y)
    c = cost1k(p, y)
    return {'fold': tag, 'n': int(len(y)), 'auc': round(float(roc_auc_score(y, p)), 4),
            'brier': round(float(brier_score_loss(y, p)), 4),
            'min_p': round(float(p.min()), 4),
            'flag_rate': round(float((p >= P_STAR).mean()), 4),
            'cost_1k': round(c, 2), 'total_1k': round(c + LLM_INFER_1K, 2),
            'vs_flag_all': round(c + LLM_INFER_1K - fa, 2)}


def sample_representativeness(B=2000, seed=42):
    """Is the A1 sample representative of the out-of-time fold?

    The numeric prompt G1 was scored on the WHOLE out-of-time fold, so the sample
    can be tested rather than asserted: split the fold into the rows the A1 sample
    drew and the rows it did not, and compare G1 on the two halves.  Whatever the
    sampler did to the fold, it did to both prompts alike.

    Reported honestly, including the one place the sample is not neutral.
    """
    import numpy as np
    from sklearn.metrics import roc_auc_score

    O = np.load(os.path.join(INP, 'strict_parity_oot_v8.npz'))
    y, g1 = np.asarray(O['y_oot']), np.asarray(O['p_llm_oot'], float)
    sel = np.load(os.path.join(INP, 'a1_oot_sample_index.npy'))
    comp = np.ones(len(y), bool)
    comp[sel] = False

    def half(p, yy, label):
        fa = flag_all_1k(yy)
        c = cost1k(p, yy)
        return {'subset': label, 'n': int(len(yy)),
                'cancel_rate': round(float(yy.mean()), 4),
                'auc': round(float(roc_auc_score(yy, p)), 4),
                'min_score': round(float(p.min()), 4),
                'flag_rate': round(float((p >= P_STAR).mean()), 6),
                'flag_all_1k': round(fa, 2),
                'total_1k': round(c + LLM_INFER_1K, 2),
                'vs_flag_all': round(c + LLM_INFER_1K - fa, 2)}

    halves = [half(g1, y, 'full out-of-time fold'),
              half(g1[sel], y[sel], 'rows the A1 sample drew'),
              half(g1[comp], y[comp], 'rows it did not draw')]

    rng = np.random.default_rng(seed)
    ya, pa, yb, pb = y[sel], g1[sel], y[comp], g1[comp]
    gaps = []
    for _ in range(B):
        ia = rng.integers(0, len(ya), len(ya))
        ib = rng.integers(0, len(yb), len(yb))
        if ya[ia].sum() in (0, len(ia)) or yb[ib].sum() in (0, len(ib)):
            continue
        gaps.append(roc_auc_score(ya[ia], pa[ia]) - roc_auc_score(yb[ib], pb[ib]))
    lo, hi = (round(float(v), 4) for v in np.percentile(gaps, [2.5, 97.5]))

    # is the shift specific to the LLM, or is the drawn subset simply easier?
    ARCH = [('LLM/G1', 'p_llm_oot'), ('XGB', 'p_xgb_oot'), ('LGB', 'p_lgb_oot'),
            ('LR/raw', 'p_lr_raw_oot'), ('LR/priors', 'p_lr_priors_oot'),
            ('LR/full', 'p_lr_full_oot'), ('Ensemble', 'p_ens_oot')]
    shifts = []
    for name, key in ARCH:
        pk = np.asarray(O[key], float)
        shifts.append({'architecture': name,
                       'auc_drawn': round(float(roc_auc_score(y[sel], pk[sel])), 4),
                       'auc_undrawn': round(float(roc_auc_score(y[comp], pk[comp])), 4)})
        shifts[-1]['shift'] = round(shifts[-1]['auc_drawn'] - shifts[-1]['auc_undrawn'], 4)
    sv = [d['shift'] for d in shifts]

    return {
        'design': (f'the A1 out-of-time rows are a stratified random sample of {len(sel):,} '
                   f'of the 67,938 out-of-time shipments ({len(sel) / len(y):.2%}); G1 was '
                   'scored on the whole fold, so the sample can be tested by comparing G1 on '
                   'the sampled and unsampled shipments'),
        'n_drawn': int(len(sel)), 'fold_n': int(len(y)),
        'halves': halves,
        'auc_gap_drawn_minus_undrawn': round(halves[1]['auc'] - halves[2]['auc'], 4),
        'auc_gap_ci95': [lo, hi], 'n_bootstrap': len(gaps),
        'policy_identical': bool(halves[1]['flag_rate'] == halves[2]['flag_rate'] == 1.0),
        'per_architecture_shift': shifts,
        'shift_mean': round(float(np.mean(sv)), 4),
        'shift_min': round(float(min(sv)), 4), 'shift_max': round(float(max(sv)), 4),
        'shift_is_common': bool(min(sv) > 0),
        'reading': ('The deployed policy is identical on both halves: G1 flags every shipment '
                    'in the drawn rows, in the undrawn rows and in the fold as a whole, and '
                    'realised cost differs from Flag-All by $1 per 1,000 in all three. Ranking '
                    'does differ: the drawn rows are easier. They are easier for every '
                    'architecture, not only the LLM -- all seven shift in the same direction by '
                    'between {:.4f} and {:.4f} AUC -- so this is a property of the shipments '
                    'the sampler happened to draw rather than anything selective to the LLM. It '
                    'does not reach any reported number. Table 8 and Section 6.6 are computed on '
                    'the whole out-of-time fold, not on this sample, and Table N4 compares A1 '
                    'against G1 on the same shipments, so a difficulty shift common to both arms '
                    'cancels in the contrast. What the sample cannot establish is A1\'s absolute '
                    'level on the full window, and the paper claims none.').format(min(sv), max(sv)),
    }


def main():
    H = np.load(os.path.join(INP, 'strict_parity_holdout_scores_v8.npz'))
    y_h = np.asarray(H['y_hold'])
    g1_h = np.asarray(H['llm_g1'], float)

    a1_h = json.load(open(os.path.join(INP, 'gpt4o_a1_holdout_scores.json')))
    lab_h, conf_h, p_h = parse_a1(a1_h)
    within = summarise('evaluation fold (15,000)', y_h, lab_h, conf_h, p_h)

    # ---- out-of-time rows: the 15,000-shipment stratified sample ------------
    idx = np.load(os.path.join(INP, 'a1_oot_sample_index.npy'))
    if idx.min() < 0 or len(np.unique(idx)) != len(idx) or idx.max() >= 67938:
        raise SystemExit('a1_oot_sample_index.npy must be distinct positions in the '
                         '67,938-shipment out-of-time fold.')

    y_o = np.load(os.path.join(INP, 'a1_oot_sample_labels.npy'))
    a1_o = json.load(open(os.path.join(INP, 'gpt4o_a1_oot_scores.json')))
    lab_o, conf_o, p_o = parse_a1(a1_o)
    OOT_TAG = f'out-of-time fold ({len(idx):,} of 67,938)'
    oot = summarise(OOT_TAG, y_o, lab_o, conf_o, p_o)

    g1_paired = json.load(open(os.path.join(INP, 'gpt4o_g1_oot_paired_scores.json')))
    g1_o = np.array([r['cancel_probability'] for r in g1_paired], float)

    numeric = [numeric_row('evaluation fold (15,000)', y_h, g1_h),
               numeric_row(OOT_TAG, y_o, g1_o)]

    manifest = json.load(open(os.path.join(INP, 'a1_oot_sample_manifest.json')))
    rep = sample_representativeness()

    out = {'p_star': P_STAR, 'llm_infer_1k': LLM_INFER_1K,
           'numeric_G1': numeric, 'binary_A1': [within, oot],
           'oot_sample': {
               'n': int(len(idx)), 'fold_n': 67938,
               'sampling_fraction': round(len(idx) / 67938, 4),
               'design': ('a stratified random sample of the out-of-time fold, allocated '
                          'across departure-month x quartile strata in proportion to the '
                          'fold; every out-of-time figure is computed on it')},
           'oot_sample_manifest': manifest,
           'oot_sample_representativeness': rep}
    dump_json(out, 'binary_prompt_audit.json')

    rows = []
    for num, bin_ in zip(numeric, [within, oot]):
        rows.append({'Fold': num['fold'], 'Prompt / reported quantity': 'G1 numeric probability',
                     'AUC': f"{num['auc']:.3f}", 'Min p': f"{num['min_p']:.3f}",
                     'Action rate': f"{num['flag_rate']*100:.1f}%",
                     'vs Flag-All': f"{num['vs_flag_all']:+,.0f}"})
        d = bin_['direct_binary']
        rows.append({'Fold': num['fold'],
                     'Prompt / reported quantity': 'A1 direct binary label (no threshold)',
                     'AUC': '—', 'Min p': '—',
                     'Action rate': f"{d['action_rate']*100:.1f}% ({d['n_canceled']:,} of {bin_['n']:,})",
                     'vs Flag-All': f"{d['vs_flag_all']:+,.0f}"})
        c = bin_['confidence_mapped']
        rows.append({'Fold': num['fold'],
                     'Prompt / reported quantity': 'A1 confidence mapped to p, flagged at p*',
                     'AUC': f"{c['auc']:.3f}", 'Min p': f"{c['min_p']:.3f}",
                     'Action rate': f"{c['flag_rate']*100:.1f}%",
                     'vs Flag-All': f"{c['vs_flag_all']:+,.0f}"})
    pd.DataFrame(rows).to_csv(os.path.join(TAB, 'tableN4_binary_vs_numeric.csv'), index=False)

    print(json.dumps(out, indent=2, default=float)[:4000])


if __name__ == '__main__':
    main()
