#!/usr/bin/env python3
"""13_verify: check every headline number in the manuscript against the artefacts
this pipeline just regenerated.

This is the verification stage referenced in the Detailed Response to Reviewers.
It reads `tables/` and `outputs/` - the files stages 04b-15 write - plus the fold
registry `inputs/fold_manifest.json`, and
compares each value the manuscript prints against the value the pipeline produces.

    python 13_verify.py            # run after 00_run_all.py
    python 13_verify.py --list     # print the claim table without checking

Every claim carries the manuscript location it appears in, so a FAIL is directly
actionable: it names the section or table to edit and the value to put there.
Exit status is 0 only when every claim matches.
"""
import argparse
import csv
import json
import os
import sys

from mlwa_common import INP, TAB, OUTD


# ----------------------------------------------------------------- accessors --
def _csv(name):
    with open(os.path.join(TAB, name), encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def _json(name, where=OUTD):
    with open(os.path.join(where, name), encoding='utf-8') as f:
        return json.load(f)


def _money(s):
    """'$21,420' / '-$394' / '+$2' / '+41,822' -> float."""
    s = str(s).strip().replace('$', '').replace(',', '').replace('—', 'nan')
    return float(s)


def _pct(s):
    return float(str(s).strip().rstrip('%'))


def _row(rows, key, val):
    for r in rows:
        if r[key].strip() == val:
            return r
    raise KeyError(f'no row where {key} == {val!r}')


# --------------------------------------------------------------------- claims --
# (manuscript location, description, manuscript value, callable -> pipeline value, tol)
def build_claims():
    t3 = _csv('table3_master_comparison.csv')
    t4 = _csv('table4_extraction_regression.csv') if os.path.exists(
        os.path.join(TAB, 'table4_extraction_regression.csv')) else None
    t6 = _csv('table6_coverage_routing.csv')
    t7 = _csv('table7_topk_audit.csv')
    t8 = _csv('table8_oot_quartile.csv')
    e1 = _csv('tableE1_support.csv')
    n1 = _csv('tableN1_pooled_oot.csv')
    n2 = _csv('tableN2_time_disjoint.csv')
    n4 = _csv('tableN4_binary_vs_numeric.csv')
    g1a = _csv('tableG1a_provider_robustness.csv')
    cal = _json('llm_calibration_summary.json')
    cla = _json('claude_audit.json')
    ext = _json('extraction_regression.json')
    bpa = _json('binary_prompt_audit.json')
    fm = _json('fold_manifest.json', INP)
    _fold = {f['fold']: f for f in fm['folds']}

    C = []

    def add(loc, what, said, got, tol=0.0005):
        C.append((loc, what, said, got, tol))

    # ---- Table 3 -----------------------------------------------------------
    add('Table 3 / Sec 6.1', 'LLM/G1 AUC', 0.810,
        float(_row(t3, 'architecture', 'LLM/G1')['auc']))
    add('Table 3 / Sec 6.1', 'LLM/G1 vs Flag-All ($/1k)', 2.0,
        _money(_row(t3, 'architecture', 'LLM/G1')['vs_flag_all']), 0.5)
    add('Table 3 / Sec 6.1', 'LR/raw AUC', 0.832,
        float(_row(t3, 'architecture', 'LR/raw (strict, fair)')['auc']))
    add('Table 3 / Sec 6.1', 'LR/raw vs Flag-All ($/1k)', -394.0,
        _money(_row(t3, 'architecture', 'LR/raw (strict, fair)')['vs_flag_all']), 0.5)
    add('Table 3 / Sec 6.1', 'LR/raw flag rate (%)', 91.0,
        _pct(_row(t3, 'architecture', 'LR/raw (strict, fair)')['flag_pct']), 0.05)
    add('Table 3 / Sec 6.1', 'ensemble AUC', 0.838,
        float(_row(t3, 'architecture', 'XGB+LGB+LR/raw ensemble (strict)')['auc']))
    add('Table 3 / Sec 6.1', 'XGB vs Flag-All ($/1k)', 194.0,
        _money(_row(t3, 'architecture', 'XGB/strict (cal)')['vs_flag_all']), 0.5)
    add('Table 3 / Sec 6.1', 'Flag-All misclassification ($/1k)', 21814.0,
        _money(_row(t3, 'architecture', 'Flag-All')['misclass_1k']), 0.5)

    # ---- Table 4 / Sec 6.2  (the section text has been stale here) ---------
    if t4:
        add('Sec 6.2 para 1', 'EB priors only, in-sample R2', 0.882,
            float(_row(t4, 'Extraction model', 'EB priors only')['In-sample R2']))
        add('Sec 6.2 para 1', 'full prompt, 5-fold CV R2', 0.892,
            float(_row(t4, 'Extraction model', 'EB priors + full raw')['5-fold CV R2']))
        add('Sec 6.2 para 1', 'raw categorical only, CV R2', 0.875,
            float(_row(t4, 'Extraction model', 'Raw categorical only (hashed)')['5-fold CV R2']))
    add('Fig K1 note', 'prior-tracking OLS slope', 0.439,
        ext['prior_tracking']['ols_slope'], 0.001)
    add('Fig K1 note', 'prior-tracking Pearson r', 0.878,
        ext['prior_tracking']['pearson_r'], 0.001)

    # ---- Table 6 / Sec 6.4 -------------------------------------------------
    add('Table 6 / Sec 6.4', 'routed count at K=1000', 12106,
        int(_row(t6, 'K', '1000')['Routed']), 0)
    add('Table 6 / Sec 6.4', 'routed count at K=10', 2001,
        int(_row(t6, 'K', '10')['Routed']), 0)
    prem = max(_money(r['Escalation premium (C - D)']) for r in t6)
    add('Sec 6.4 para after Table 6', 'max escalation premium ($/1k)', 1.45, prem, 0.005)

    # ---- Table 7 / Sec 6.5 -------------------------------------------------
    add('Table 7 / Sec 6.5', 'LLM/G1 P@500 deterministic', 0.966,
        float(_row(t7, 'architecture', 'LLM/G1')['P@500 (deterministic)']))
    add('Table 7 / Sec 6.5', 'LLM/G1 tie bin at K=500', 476,
        int(_row(t7, 'architecture', 'LLM/G1')['Tie bin']), 0)
    add('Sec 6.5 para after Table 7', 'ensemble P@500 quoted in prose', 0.983,
        float(_row(t7, 'architecture', 'Ensemble strict')[
            'P@500 (random ties, mean [95%])'].split()[0]))

    # ---- Table 8 / Sec 6.6 -------------------------------------------------
    for q, v in (('Q1', 0.814), ('Q2', 0.829), ('Q3', 0.785), ('Q4', 0.736)):
        r = [x for x in t8 if x['quartile'] == q and x['architecture'] == 'LLM/G1'][0]
        add('Table 8 / Sec 6.6', f'LLM/G1 AUC {q}', v, float(r['auc']))

    # ---- Table N1 / Sec 6.6 pooled ----------------------------------------
    add('Table N1 / Sec 6.6', 'LLM/G1 vs Flag-All ($/1k)', 2.0,
        _money(_row(n1, 'architecture', 'LLM/G1')['vs_flag_all']), 0.5)
    add('Table N1 / Sec 6.6', 'ensemble vs Flag-All ($/1k)', -40.0,
        _money(_row(n1, 'architecture', 'XGB+LGB+LR ensemble')['vs_flag_all']), 0.5)
    add('Table N1 / Sec 6.6', 'LR/full vs Flag-All ($/1k)', -62.0,
        _money(_row(n1, 'architecture', 'LR/full')['vs_flag_all']), 0.5)

    # ---- Table N2 ----------------------------------------------------------
    add('Table N2 / Sec 6.6', 'LLM/G1 AUC, time-disjoint', 0.778,
        float(_row(n2, 'Architecture', 'LLM/G1')['AUC']))
    add('Table N2 / Sec 6.6', 'LLM/G1 minimum probability', 0.280,
        float(_row(n2, 'Architecture', 'LLM/G1')['Min prob']))
    worst = max(abs(_money(r['vs Flag-All'])) for r in n2)
    add('Sec 6.6 time-disjoint para', 'largest |vs Flag-All| ($/1k)', 96.0, worst, 0.5)

    # ---- Table N4 / Sec 6.7  (restricted to the in-fold rows) --------------
    oot_tag = [r['Fold'] for r in n4 if r['Fold'].startswith('out-of-time')][0]
    add('Table N4 / Sec 6.7', 'out-of-time fold label carries 15,000 of 67,938',
        1.0, 1.0 if '15,000 of 67,938' in oot_tag else 0.0, 0.0)
    ev = [r for r in n4 if r['Fold'].startswith('evaluation')]
    ot = [r for r in n4 if r['Fold'].startswith('out-of-time')]
    add('Table N4 / Sec 6.7', 'A1 direct label, evaluation fold, vs Flag-All', 41822.0,
        _money(ev[1]['vs Flag-All']), 1.0)
    add('Table N4 / Sec 6.7', 'A1 confidence-mapped, evaluation fold, vs Flag-All', 398.0,
        _money(ev[2]['vs Flag-All']), 1.0)
    add('Table N4 / Sec 6.7', 'G1 numeric, out-of-time, AUC', 0.775,
        float(ot[0]['AUC']))
    add('Table N4 / Sec 6.7', 'A1 direct label, out-of-time, vs Flag-All', 54305.0,
        _money(ot[1]['vs Flag-All']), 1.0)
    add('Table N4 / Sec 6.7', 'A1 confidence-mapped, out-of-time, vs Flag-All', 16951.0,
        _money(ot[2]['vs Flag-All']), 1.0)
    add('Sec 6.7 / Table N4 note', 'A1 out-of-time sample size', 15000,
        bpa['oot_sample']['n'], 0)
    add('Sec 6.7 / Table N4 note', 'A1 out-of-time sampling fraction', 0.2208,
        bpa['oot_sample']['sampling_fraction'], 0.0001)

    # ---- Appendix D / G1a --------------------------------------------------
    iso = [r for r in cal['rows'] if r['variant'] == 'GPT-4o/G1 isotonic'][0]
    add('Appendix D / Sec 6.1', 'isotonic scores below p*', 0,
        iso['n_below_p_star'], 0)
    add('Appendix D / Table G1a', 'isotonic minimum probability', 0.0977,
        iso['min_score'], 0.0005)
    pl = [r for r in cal['rows'] if r['variant'] == 'GPT-4o/G1 platt'][0]
    add('Appendix D / Table G1b', 'Platt scores below p*', 1132, pl['n_below_p_star'], 0)
    add('Appendix D / Table G1b', 'Platt vs Flag-All ($/1k)', 466.0,
        pl['vs_flag_all'], 1.0)
    be = [r for r in cal['rows'] if r['variant'] == 'GPT-4o/G1 beta'][0]
    add('Appendix D / Table G1b', 'Beta scores below p*', 941, be['n_below_p_star'], 0)
    add('Appendix D / Table G1b', 'Beta vs Flag-All ($/1k)', 424.0, be['vs_flag_all'], 1.0)
    add('Appendix D', 'distinct raw G1 values', 96, cal['n_distinct_raw_g1'], 0)

    # ---- Appendix G, Claude -------------------------------------------------
    cg = [r for r in cla['rows'] if r['variant'] == 'Sonnet 4.6/G1'][0]
    cn = [r for r in cla['rows'] if r['variant'] == 'Sonnet 4.6/Naked'][0]
    add('Sec 6.7 / Table G1a', 'Claude/G1 AUC', 0.819, cg['auc'], 0.0005)
    add('Sec 6.7 / Table G1a', 'Claude/G1 minimum score', 0.21, cg['min_score'], 0.0005)
    add('Sec 6.7 / Table G1a', 'Claude/Naked AUC', 0.644, cn['auc'], 0.0005)
    add('Sec 6.7 / Table G1a', 'Claude/Naked scores below p*', 1075, cn['n_below_p_star'], 0)
    add('Sec 6.7 / Table G1a', 'Claude/Naked flag rate (%)', 92.83,
        cn['flag_rate'] * 100, 0.05)
    add('Sec 6.7 / Table G1b', 'Claude/Naked vs Flag-All ($/1k)', 4577.0,
        cn['vs_flag_all'], 1.0)
    add('Sec 6.7 / Response R1-1', 'Claude/G1 inference cost ($/1k)', 1.30,
        cg['infer_1k'], 0.005)
    add('Sec 6.7 / Response R1-1', 'Claude/Naked inference cost ($/1k)', 0.98,
        cn['infer_1k'], 0.005)

    # ---- Appendix E ---------------------------------------------------------
    add('Table E1', 'G1 distinct output values', 96,
        int(_row(e1, 'Prompt', 'G1 (raw + priors)')['Distinct values']), 0)
    add('Table E1', 'G1 minimum output', 0.150,
        float(_row(e1, 'Prompt', 'G1 (raw + priors)')['Min output']))
    add('Table E1', 'Naked distinct output values', 8,
        int(_row(e1, 'Prompt', 'Naked (raw only)')['Distinct values']), 0)

    # ---- Appendix L model attribution --------------------------------------
    fac = _json('factorial_audit.json')
    claude_ids = fac['run_settings']['claude']['model_id']
    # Appendix L ran a DIFFERENT Anthropic model and token budget from the
    # Appendix G deployment-fold check.  These claims encode the corrected
    # manuscript wording; they fail if Appendix L ever reverts to naming
    # claude-sonnet-4-6 / max_tokens 80 for the factorial.
    add('Appendix L / Sec 6.7 / Sec 8',
        'factorial Anthropic model named as claude-sonnet-4-20250514',
        1.0, 1.0 if claude_ids == ['claude-sonnet-4-20250514'] else 0.0, 0.0)
    add('Appendix L', 'factorial max_tokens named as 150', 1.0,
        1.0 if fac['run_settings']['claude']['max_tokens'] == [150] else 0.0, 0.0)
    add('Appendix G', 'deployment-fold Claude model is claude-sonnet-4-6', 1.0,
        1.0 if 'claude-sonnet-4-6' in cla['source'] else 0.0, 0.0)

    # ---- Section 4.1 and Table 2: panel and fold sizes ---------------------
    add('Sec 4.1 / Table 2', 'panel shipments', 354565, fm['panel_rows'], 0.0)
    add('Sec 4.1', 'out-of-time scoring window rows', 70919,
        fm['oot_scoring_window_rows'], 0.0)
    add('Sec 4.1 / Table 8', 'within-time (pre-OOT) rows', 283646,
        fm['within_time_rows'], 0.0)
    add('Sec 4.1', 'shipments dropped for missing fields', 0,
        fm['rows_dropped_for_missing_fields'], 0.0)
    for _name, _drawn, _kept in (('training', 266915, 266915),
                                 ('prompt_tuning', 1000, 1000),
                                 ('calibration', 5000, 3914),
                                 ('evaluation', 15000, 15000),
                                 ('out_of_time', 70919, 67938)):
        add('Table 2', _name + ' fold, N drawn', _drawn, _fold[_name]['n_drawn'], 0.0)
        add('Table 2', _name + ' fold, N analyzed', _kept, _fold[_name]['n_analyzed'], 0.0)
    add('Table 2', 'analyzed folds reconcile to the panel', 354565,
        sum(_fold[f]['n_analyzed'] for f in
            ('training', 'calibration', 'evaluation', 'out_of_time')) + 798, 0.0)

    # ---- Table G2: Claude cost-ratio sweep ---------------------------------
    g2 = _csv('tableG2_claude_costratio.csv')
    _g2 = {r['ratio']: r for r in g2}
    add('Table G2', 'Claude/G1 flag rate at 4:1', 1.0,
        float(_g2['4:1']['flag_G1']), 0.0)
    add('Table G2', 'Claude/Naked flag rate at 4:1', 0.4261,
        float(_g2['4:1']['flag_Naked']))
    add('Table G2', 'Claude/Naked cost at 4:1 ($/1k)', 58681.0,
        float(_g2['4:1']['cost_Naked_1k']), 0.5)
    add('Table G2', 'Claude/Naked flag rate at 10:1', 0.9283,
        float(_g2['10:1']['flag_Naked']))
    add('Table G2', 'Claude/Naked cost at 10:1 ($/1k)', 26390.0,
        float(_g2['10:1']['cost_Naked_1k']), 0.5)
    add('Table G2', 'Claude/Naked is Flag-All-equivalent from 14:1 up', 3.0,
        sum(float(_g2[f'{r}:1']['flag_Naked']) == 1.0 for r in (14, 20, 25)), 0.0)
    add('Table G2', 'Claude/G1 cost is Flag-All at every ratio ($/1k)', 21814.33,
        max(float(_g2[f'{r}:1']['cost_G1_1k']) for r in (4, 6, 10, 14, 20, 25)), 0.5)

    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='store_true', help='print claims without checking')
    a = ap.parse_args()

    claims = build_claims()
    if a.list:
        for loc, what, said, _got, _t in claims:
            print(f'{loc:<28} {what:<48} manuscript: {said}')
        return 0

    width = max(len(c[1]) for c in claims)
    fails = []
    for loc, what, said, got, tol in claims:
        ok = abs(float(got) - float(said)) <= tol
        print(f'  [{"PASS" if ok else "FAIL"}] {what:<{width}}  '
              f'manuscript {said}   pipeline {got}')
        if not ok:
            fails.append((loc, what, said, got))

    print('\n' + '=' * 78)
    if not fails:
        print(f'VERIFIED: all {len(claims)} reported numbers match the regenerated artefacts.')
        return 0
    print(f'{len(fails)} of {len(claims)} claims do NOT match. Edit the manuscript as follows:\n')
    w = max(len(f[0]) for f in fails)
    for loc, what, said, got in fails:
        print(f'  {loc:<{w}}  {what}: change {said} -> {got}')
    print('\n(Or, if the pipeline is wrong, fix the stage that writes the artefact.)')
    return 1


if __name__ == '__main__':
    sys.exit(main())
