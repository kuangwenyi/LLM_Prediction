"""14_claude_audit: put Claude Sonnet 4 on the evaluation fold on the same
footing as GPT-4o, from the per-instance arrays.

Claude Sonnet 4.6 is a bounded cross-provider robustness check, not a second full
audit.  This script recomputes the Claude figures reported in Table G1a from the
per-instance arrays.  It also reports the cost-ratio sweep of
Table G2, which needs no new API calls.  It does not add post-hoc
recalibration of the Claude scores, routing or Top-K capacity, or out-of-time
evaluation.  

What is reported, on the fold Claude was actually scored on: ranking, Brier,
log loss, expected calibration error under both binning rules, minimum score,
distinct values, modal share, share below the cost-implied threshold, flag rate
and realised cost.

Source arrays: claude_sonnet_{g1,raw_only}_holdout_scores.json, 15,000 rows each,
model claude-sonnet-4-6, scored 14 April 2026, carried in the MSOM Version 11/14
input sets and reproduced here byte-identically.

Reads   inputs/claude_sonnet_g1_holdout_scores.json
        inputs/claude_sonnet_raw_only_holdout_scores.json
        inputs/strict_parity_holdout_scores_v8.npz
Writes  tables/tableG1a_provider_robustness.csv  (rebuilt with both providers)
        tables/tableG2_claude_costratio.csv      (Claude cost-ratio sweep)
        outputs/claude_audit.json
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

from mlwa_common import (INP, TAB, OUTD, P_STAR, cost1k, flag_all_1k,
                         ece_equal_width, ece_quantile, dump_json)

# cost-ratio grid, identical to main-text Table 5 and Supplement Table F1
RATIOS = [4, 6, 10, 14, 20, 25]

# Claude Sonnet 4.6 public list price, verified 2026-07-29
CLAUDE_IN, CLAUDE_OUT = 3.00e-6, 15.00e-6
EPS = 1e-6


def load_scores(name):
    path = os.path.join(INP, name)
    if not os.path.exists(path):
        return None, None
    d = json.load(open(path))
    if 'idx' in d[0]:
        d = sorted(d, key=lambda r: r['idx'])
    p = np.array([r['cancel_probability'] for r in d], float)
    tok = None
    if 'input_tokens' in d[0]:
        ti = float(np.mean([r['input_tokens'] for r in d]))
        to = float(np.mean([r['output_tokens'] for r in d]))
        tok = {'mean_input_tokens': round(ti, 1), 'mean_output_tokens': round(to, 1),
               'usd_per_1000': round((ti * CLAUDE_IN + to * CLAUDE_OUT) * 1000, 4)}
    return p, tok


def diagnostics(name, p, y, infer_1k, calibration='Raw', note=''):
    fa = flag_all_1k(y)
    c = cost1k(p, y)
    vals, counts = np.unique(np.round(p, 9), return_counts=True)
    return {
        'variant': name,
        'calibration': calibration,
        'note': note,
        'n': int(len(p)),
        'auc': round(float(roc_auc_score(y, p)), 6),
        'brier': round(float(brier_score_loss(y, p)), 6),
        'log_loss': round(float(log_loss(y, np.clip(p, EPS, 1 - EPS))), 4),
        'ece_equal_width_10': round(ece_equal_width(p, y), 4),
        'ece_quantile_10': round(ece_quantile(p, y), 4),
        'min_score': round(float(p.min()), 4),
        'max_score': round(float(p.max()), 4),
        'n_distinct': int(len(vals)),
        'modal_value': float(vals[counts.argmax()]),
        'modal_share': round(float(counts.max() / len(p)), 4),
        'n_below_p_star': int((p < P_STAR).sum()),
        'share_below_p_star': round(float((p < P_STAR).mean()), 6),
        'flag_rate': round(float((p >= P_STAR).mean()), 6),
        'misclass_1k': round(c, 2),
        'infer_1k': round(infer_1k, 2),
        'total_1k': round(c + infer_1k, 2),
        'vs_flag_all': round(c + infer_1k - fa, 2),
        'D2_holds': bool((p >= P_STAR).all()),
    }


def cost_ratio_sweep(g1, nk, y):
    """Table G2: Claude flag rate and realised cost across the cost-ratio grid.

    Same convention as main-text Table 5 and Supplement Table F1 -- the ratio
    moves the decision threshold p* = 1/(1+r), while realised cost is charged at
    the elicited C_FP = $35 / C_FN = $350, so the columns are comparable to the
    GPT-4o sweep row for row.
    """
    rows = []
    for r in RATIOS:
        ps = 1.0 / (1.0 + r)
        rows.append({'ratio': f'{r}:1',
                     'p_star': round(ps, 4),
                     'flag_G1': round(float((g1 >= ps).mean()), 4),
                     'flag_Naked': round(float((nk >= ps).mean()), 4),
                     'cost_G1_1k': round(cost1k(g1, y, ps), 2),
                     'cost_Naked_1k': round(cost1k(nk, y, ps), 2)})
    return rows


def main():
    H = np.load(os.path.join(INP, 'strict_parity_holdout_scores_v8.npz'))
    y = np.asarray(H['y_hold'])
    fa = flag_all_1k(y)

    g1_c, tok_g1 = load_scores('claude_sonnet_g1_holdout_scores.json')
    nk_c, tok_nk = load_scores('claude_sonnet_raw_only_holdout_scores.json')
    if g1_c is None:
        print('  (skipping: Claude arrays not present)')
        return

    rows = [diagnostics('Sonnet 4.6/G1', g1_c, y, tok_g1['usd_per_1000'],
                        note='raw textual lattice'),
            diagnostics('Sonnet 4.6/Naked', nk_c, y, tok_nk['usd_per_1000'],
                        note='priors withheld')]
    for r, t in zip(rows, (tok_g1, tok_nk)):
        r['tokens'] = t

    sweep = cost_ratio_sweep(g1_c, nk_c, y)



    out = {
        'source': ('claude_sonnet_{g1,raw_only}_holdout_scores.json; model '
                   'claude-sonnet-4-6; scored 14 April 2026; 15,000-shipment '
                   'evaluation fold, identical prompts, features and priors to GPT-4o'),
        'not_evaluated': ('post-hoc recalibration, routing, Top-K capacity, and the '
                          'out-of-time fold (no Claude array exists); Claude is a '
                          'bounded robustness check and the paper says so'),
        'p_star': P_STAR, 'flag_all_1k': round(fa, 2),
        'rows': rows,
        'cost_ratio_sweep': sweep,
    }
    dump_json(out, 'claude_audit.json')

    # Table G2: cost-ratio sweep for both Claude prompts
    pd.DataFrame(sweep).to_csv(
        os.path.join(TAB, 'tableG2_claude_costratio.csv'), index=False)

    # rebuild Table G1a with the Claude rows alongside GPT-4o
    cal = json.load(open(os.path.join(OUTD, 'llm_calibration_summary.json')))
    R = {r['variant']: r for r in cal['rows']}
    order = [('GPT-4o/G1 textual', R['GPT-4o/G1 raw'], 'Yes', 'OpenAI', 'Raw'),
             ('GPT-4o/G1 isotonic', R['GPT-4o/G1 isotonic'], 'Yes', 'OpenAI', 'Isotonic'),
             ('GPT-4o/G1 Platt', R['GPT-4o/G1 platt'], 'Yes', 'OpenAI', 'Platt'),
             ('GPT-4o/G1 Beta', R['GPT-4o/G1 beta'], 'Yes', 'OpenAI', 'Beta'),
             ('GPT-4o/Naked', R['GPT-4o/Naked raw'], 'No', 'OpenAI', 'Raw'),
             ('Sonnet 4.6/G1', rows[0], 'Yes', 'Anthropic', 'Raw'),
             ('Sonnet 4.6/Naked', rows[1], 'No', 'Anthropic', 'Raw')]
    tbl = [{'Variant': label, 'Priors?': pr, 'Provider': prov, 'Calibration': cb,
            'AUC': f"{r['auc']:.3f}", 'Brier': f"{r['brier']:.3f}",
            'Min': f"{r['min_score']:.4f}", 'Distinct': f"{r['n_distinct']:,}",
            'Below p*': f"{r['n_below_p_star']:,}",
            'Flag@p*': f"{r['flag_rate'] * 100:.2f}%",
            'vs Flag-All': (f"{r['vs_flag_all']:+,.0f}" if abs(r['vs_flag_all']) >= 10
                            else f"{r['vs_flag_all']:+.2f}")}
           for label, r, pr, prov, cb in order]
    pd.DataFrame(tbl).to_csv(os.path.join(TAB, 'tableG1a_provider_robustness.csv'), index=False)

    print('  -> tableG1a_provider_robustness.csv')
    print('  -> tableG2_claude_costratio.csv')
    print(f'[14] Claude audited on the {len(y):,}-shipment evaluation fold '
          f'(Flag-All ${fa:,.0f}/1k)')
    hdr = f"  {'variant':<26}{'AUC':>7}{'Brier':>8}{'min':>8}{'#dist':>7}{'modal':>8}{'<p*':>7}{'flag%':>9}{'vsFA':>9}  D2"
    print(hdr)
    for r in rows:
        print(f"  {r['variant']:<26}{r['auc']:>7.3f}{r['brier']:>8.3f}{r['min_score']:>8.3f}"
              f"{r['n_distinct']:>7}{r['modal_share'] * 100:>7.1f}%{r['n_below_p_star']:>7}"
              f"{r['flag_rate'] * 100:>8.2f}%{r['vs_flag_all']:>+9.0f}  "
              f"{'yes' if r['D2_holds'] else 'NO'}")


if __name__ == '__main__':
    main()
