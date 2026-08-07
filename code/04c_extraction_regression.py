"""04c_extraction_regression: Table 4, the information-set ablation of LLM/G1 output.

Table 4 of the manuscript reports how much of the prompted LLM's textual
probability can be reconstructed from subsets of the fields the prompt
serialises.  This script computes it from the released artefacts.

Estimator rule (stated in the Table 4 note): ordinary least squares when the
design has at most 13 columns, ridge with alpha = 1 otherwise.

Reads   inputs/llm_row_data_v8_holdout_deid.json   prompt fields, de-identified
        inputs/strict_parity_holdout_scores_v8.npz  llm_g1 dependent variable
Writes  tables/table4_extraction_regression.csv
        outputs/extraction_regression.json
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from mlwa_common import INP, TAB, dump_json

SEED = 42
N_FOLDS = 5
RIDGE_ALPHA = 1.0
OLS_MAX_P = 13

CAT = ['origin', 'final_destination', 'origin_type', 'origin_region',
       'destination_type', 'dest_region', 'program_code', 'shipment_mode',
       'movement_type', 'scac']
NUM = ['miles_num', 'planned_transit_hrs', 'depart_hour', 'depart_dow', 'depart_month']
EB = ['carrier_lane_cancel_rate', 'carrier_cancel_rate', 'lane_cancel_rate',
      'region_cancel_rate', 'program_cancel_rate', 'origin_type_cancel_rate',
      'dest_type_cancel_rate', 'movement_cancel_rate']


def design(df, use_num, use_cat, use_eb):
    blocks, p = [], 0
    if use_num:
        Xn = StandardScaler().fit_transform(
            df[NUM].apply(pd.to_numeric, errors='coerce').fillna(0).values)
        blocks.append(csr_matrix(Xn)); p += Xn.shape[1]
    if use_eb:
        Xe = StandardScaler().fit_transform(
            df[EB].apply(pd.to_numeric, errors='coerce').fillna(0).values)
        blocks.append(csr_matrix(Xe)); p += Xe.shape[1]
    if use_cat:
        txt = df.apply(lambda r: ' '.join(f'{c}={r[c]}' for c in CAT), axis=1).tolist()
        hv = HashingVectorizer(n_features=2 ** 14, alternate_sign=False, token_pattern=r'\S+')
        Xc = hv.transform(txt)
        keep = np.asarray((Xc != 0).sum(axis=0)).ravel() > 0   # occupied hash columns
        Xc = Xc[:, keep]
        blocks.append(Xc); p += int(keep.sum())
    X = hstack(blocks).tocsr() if len(blocks) > 1 else blocks[0]
    return X, p


def fit_report(X, p, y):
    est = 'OLS' if p <= OLS_MAX_P else 'Ridge'
    def new():
        return LinearRegression() if est == 'OLS' else Ridge(alpha=RIDGE_ALPHA)
    Xd = X.toarray() if (est == 'OLS' and hasattr(X, 'toarray')) else X
    m = new().fit(Xd, y)
    in_sample = r2_score(y, m.predict(Xd))
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    pred = np.empty_like(y)
    for tr, te in kf.split(np.arange(X.shape[0])):
        Xtr = Xd[tr]; Xte = Xd[te]
        pred[te] = new().fit(Xtr, y[tr]).predict(Xte)
    return est, float(in_sample), float(r2_score(y, pred))


def main():
    rows_path = os.path.join(INP, 'llm_row_data_v8_holdout_deid.json')
    df = pd.DataFrame(json.load(open(rows_path)))
    H = np.load(os.path.join(INP, 'strict_parity_holdout_scores_v8.npz'))
    y = np.asarray(H['llm_g1'], float)
    assert len(df) == len(y), f'{len(df)} prompt rows vs {len(y)} LLM scores'

    specs = [('Raw numeric only', 'mileage, transit, hour, DOW, month', True, False, False),
             ('Raw categorical only (hashed)', 'hashed identifiers', False, True, False),
             ('Raw numeric + raw categorical', 'full raw record', True, True, False),
             ('EB priors only', 'eight shrunk rates', False, False, True),
             ('EB priors + full raw', 'all prompt fields', True, True, True)]

    out = []
    for name, feats, un, uc, ue in specs:
        X, p = design(df, un, uc, ue)
        est, r2_in, r2_cv = fit_report(X, p, y)
        out.append({'model': name, 'features': feats, 'p': p,
                    'r2_in_sample': round(r2_in, 3), 'r2_cv5': round(r2_cv, 3),
                    'estimator': est})
        print(f'  {name:<32} p={p:<6} in={r2_in:.3f} cv={r2_cv:.3f} ({est})')

    pd.DataFrame([{'Extraction model': r['model'], 'Features': r['features'],
                   'p': f"{r['p']:,}", 'In-sample R2': f"{r['r2_in_sample']:.3f}",
                   '5-fold CV R2': f"{r['r2_cv5']:.3f}", 'Estimator': r['estimator']}
                  for r in out]).to_csv(
        os.path.join(TAB, 'table4_extraction_regression.csv'), index=False)

    # univariate prior-tracking statistic quoted in Supplement Figure K1
    prior = pd.to_numeric(df['carrier_cancel_rate'], errors='coerce').fillna(0).values
    r = float(np.corrcoef(prior, y)[0, 1])
    slope = float(np.polyfit(prior, y, 1)[0])
    dump_json({'n': int(len(y)), 'seed': SEED, 'n_folds': N_FOLDS,
               'ridge_alpha': RIDGE_ALPHA, 'ols_max_p': OLS_MAX_P, 'rows': out,
               'prior_tracking': {'pearson_r': round(r, 3), 'ols_slope': round(slope, 3)}},
              'extraction_regression.json')
    print(f'  prior tracking: Pearson r = {r:.3f}, slope = {slope:.3f}')


if __name__ == '__main__':
    main()
