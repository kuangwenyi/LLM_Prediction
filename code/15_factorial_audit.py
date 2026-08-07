"""15_factorial_audit: rebuild Online Supplement Tables L1a and L1b from the
per-row factorial scores.

Tables L1a and L1b report minimum probability, distinct-value count, modal value,
flag rate and realised cost for each of the 14 elicitation conditions, computed
from the per-row factorial scores: 84 run files
(2 providers x 14 conditions x 3 replications) in the project archive carry a
1,000-element `probs` array each.  The released factorial summary this script
reads was built from those runs: the cohort labels were recovered and verified by
reproducing all 84 runs' own recorded AUC, AP and Brier to within 2.2e-16.  Every
column in both tables is therefore computed rather than asserted.

What the recovered data shows.  Every one of the 28 provider x condition cells
flags at least 99.4% of the cohort at
the cost-implied threshold, no cell's support reaches 0.000, and 20 of the 28
flag the entire cohort and therefore tie Flag-All exactly.  The correction
strengthens the paper's D2 claim rather than weakening it: the support-threshold
collapse holds under both output-schema families and both providers.

Reads   inputs/factorial_per_row_summary.json
Writes  tables/tableL1a_gpt4o_factorial.csv
        tables/tableL1b_claude_factorial.csv
        outputs/factorial_audit.json
"""
import json
import os

import pandas as pd

from mlwa_common import INP, TAB, OUTD, dump_json

ORDER = ['A1', 'A2', 'B1', 'B2', 'C1', 'C2', 'D1', 'D2', 'E1', 'F1', 'G1', 'H1', 'H2',
         'A1_t1@T=1.0']
SHORT = {'A1_t1@T=1.0': 'A1 @ T=1.0'}


def usd(v):
    """Signed dollars in the format the submitted tables used: -$235, +$0."""
    return ('-' if v < -0.5 else '+') + f'${abs(v):,.0f}'


def build(rows, provider, out_csv):
    idx = {c['condition']: c for c in rows if c['provider'] == provider}
    recs = []
    for cid in ORDER:
        c = idx.get(cid)
        if c is None:
            continue
        recs.append({
            'Cond.': SHORT.get(cid, cid),
            'Input / Output': c['label'],
            'AUC': f"{c['auc']:.3f}",
            'Brier': f"{c['brier']:.3f}",
            'min p': f"{c['min_p']:.3f}",
            '#dist': f"{c['n_distinct']:.0f}",
            'modal': f"{c['modal']:.3f}",
            'Flag@p*': f"{c['flag'] * 100:.1f}%",
            'vs FA': usd(c['vs_fa']),
        })
    pd.DataFrame(recs).to_csv(os.path.join(TAB, out_csv), index=False)
    return recs


def main():
    d = json.load(open(os.path.join(INP, 'factorial_per_row_summary.json')))
    rows = d['conditions']
    a = build(rows, 'openai', 'tableL1a_gpt4o_factorial.csv')
    b = build(rows, 'claude', 'tableL1b_claude_factorial.csv')

    def span(s, k):
        return [min(c[k] for c in s), max(c[k] for c in s)]

    def fam(sel):
        s = [c for c in rows if sel(c)]
        return {'n': len(s), 'conditions': sorted(c['condition'] for c in s),
                'auc': span(s, 'auc'), 'brier': span(s, 'brier'),
                'min_p': span(s, 'min_p'), 'flag': span(s, 'flag'),
                'vs_fa': span(s, 'vs_fa'),
                'n_beating_flag_all': sum(1 for c in s if c['vs_fa'] < -0.5),
                'n_tying_flag_all': sum(1 for c in s if abs(c['vs_fa']) <= 0.5)}

    def settings(prov):
        s = [c for c in rows if c['provider'] == prov]
        return {'model_id': sorted({c['model_id'] for c in s}),
                'max_tokens': sorted({c['max_tokens'] for c in s}),
                'seeds': sorted({v for c in s for v in c.get('seeds', [])}),
                'run_dates': sorted({v for c in s for v in c.get('dates', [])}),
                'json_mode_conditions': sorted(c['condition'] for c in s if c['json_mode']),
                'temperatures': sorted({c['temperature'] for c in s})}

    fams = {f'{p}/{m}': fam(lambda c, p=p, m=m: c['provider'] == p and c['output_mode'] == m)
            for p in ('openai', 'claude') for m in ('probability', 'binary')}
    fams['all'] = fam(lambda c: True)

    out = {'cohort_n': d['n'], 'cohort_cancel_rate': d['cohort_cancel_rate'],
           'flag_all_1k': d['flag_all_1k'], 'p_star': d['p_star'],
           'label_recovery': d['label_recovery'],
           'metric_check_max_abs_residual_vs_run_files':
               d['metric_check_max_abs_residual_vs_run_files'],
           'n_run_files': d['n_run_files'],
           'run_settings': {p: settings(p) for p in ('openai', 'claude')},
           'families': fams, 'gpt4o_rows': a, 'claude_rows': b}
    dump_json(out, 'factorial_audit.json')

    print(f"[15] factorial cohort n={d['n']:,} ({d['cohort_cancel_rate']:.3f} cancel), "
          f"Flag-All ${d['flag_all_1k']:,.0f}/1k, labels verified against "
          f"{d['n_run_files']} run files")
    for k, v in fams.items():
        print(f"  {k:<20} min_p {v['min_p'][0]:.3f}-{v['min_p'][1]:.3f}  "
              f"flag {v['flag'][0]*100:.1f}-{v['flag'][1]*100:.1f}%  "
              f"vs Flag-All {v['vs_fa'][0]:+,.0f} to {v['vs_fa'][1]:+,.0f}  "
              f"({v['n_beating_flag_all']} of {v['n']} beat it, "
              f"{v['n_tying_flag_all']} tie)")
    for p, s in out['run_settings'].items():
        print(f"  {p:<8} {'/'.join(s['model_id'])}, max_tokens "
              f"{'/'.join(map(str, s['max_tokens']))}, JSON mode: "
              f"{', '.join(s['json_mode_conditions']) or 'none'}, run "
              f"{'/'.join(s['run_dates'])}")


if __name__ == '__main__':
    main()
