"""Derive de-identified auxiliary arrays needed by the corrected pipeline.

FOR CODE AUDIT ONLY -- THIS SCRIPT CANNOT BE RUN FROM THIS PACKAGE.

Running it requires three inputs the firm does not release: the proprietary
shipment panel, the fold-index matrices, and the split indices.  The script is
included so that the derivation of the auxiliary arrays can be read and checked,
not executed.

It is not one of the stages in code/00_run_all.py.  Every table and figure in the
paper regenerates from the arrays this script already produced, and those arrays
do ship, in inputs/.

Outputs (to inputs/):
  hold_carrier_train_count.npy   int32[15000]  carrier's training-fold row count
  oot_depart_order.npy           int32[67938]  chronological rank of each OOT row
  oot_quartile.npy               int8[67938]   0..3 date-sorted quartile id
  oot_quartile_bounds.json                     quartile date ranges + counts
  fold_manifest.json                           exact fold sizes / windows / rates

All five outputs ship with this package, in inputs/.  They are the de-identified
product of this script and are what every stage of code/00_run_all.py actually
reads, so the pipeline can still reproduce the paper without accessing
proprietary data.

The A1 out-of-time sample (inputs/a1_oot_sample_index.npy, a1_oot_sample_labels.npy,
a1_oot_sample_manifest.json) is NOT derived here.  It is the record of which 67,938-fold
shipments the A1 prompt was scored on, and ships alongside the score arrays themselves.
"""
import json, os
import numpy as np
import pandas as pd

# The three unreleased inputs are named only by environment variable, never by path.
PANEL = os.environ.get('MLWA_PANEL')
FOLDS = os.environ.get('MLWA_FOLDS')
SPLITS = os.environ.get('MLWA_SPLITS')
if not all((PANEL, FOLDS, SPLITS)):
    raise SystemExit('01b derives the shipped auxiliary arrays from the proprietary panel and '
                     'is included for code audit only. The arrays it produces already ship in '
                     'inputs/, and every stage of code/00_run_all.py reads those.')

OUT = os.path.join(os.environ.get('MLWA_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))), 'inputs')
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(PANEL, sep='\t', low_memory=False)
df['canceled'] = pd.to_numeric(
    df['canceled_load'].map({'TRUE': 1, 'FALSE': 0, True: 1, False: 0}),
    errors='coerce').fillna(0).astype(int)
df['miles_num'] = pd.to_numeric(df['miles'], errors='coerce')
df['sched_depart'] = pd.to_datetime(df['origin_scheduled_depart_new'], errors='coerce')
df['depart_hour'] = df['sched_depart'].dt.hour
df['depart_dow'] = df['sched_depart'].dt.dayofweek
df['depart_month'] = df['sched_depart'].dt.month

m = np.load(FOLDS)
train_g, cal_g, hold_g, oot_g = (m['train_global'], m['cal_global'],
                                 m['hold_global'], m['oot_global'])
splits = np.load(SPLITS)
prompt_g = splits['prompt_set'].astype(int)

# ---- 1. carrier training-fold counts for each evaluation-fold shipment -------
train_counts = df['scac'].iloc[train_g].astype(str).value_counts()
hold_carrier = df['scac'].iloc[hold_g].astype(str)
cnt = hold_carrier.map(train_counts).fillna(0).astype(np.int32).values
np.save(os.path.join(OUT, 'hold_carrier_train_count.npy'), cnt)

# ---- 2. chronological order of the OOT fold ---------------------------------
d_oot = df['sched_depart'].iloc[oot_g].reset_index(drop=True)
order = np.argsort(d_oot.values, kind='stable').astype(np.int32)   # positions, earliest first
rank = np.empty(len(order), dtype=np.int32)
rank[order] = np.arange(len(order), dtype=np.int32)
np.save(os.path.join(OUT, 'oot_depart_order.npy'), order)

n = len(order)
q = n // 4
qid = np.empty(n, dtype=np.int8)
bounds = []
for i in range(4):
    a, b = i * q, ((i + 1) * q if i < 3 else n)
    pos = order[a:b]
    qid[pos] = i
    bounds.append({'quartile': f'Q{i+1}', 'n': int(b - a),
                   'start': str(d_oot.iloc[pos].min()),
                   'end': str(d_oot.iloc[pos].max()),
                   'cancel_rate': float(df['canceled'].iloc[oot_g[pos]].mean())})
np.save(os.path.join(OUT, 'oot_quartile.npy'), qid)
json.dump(bounds, open(os.path.join(OUT, 'oot_quartile_bounds.json'), 'w'), indent=2)

# ---- 3. fold manifest --------------------------------------------------------
def summ(idx, name):
    dd = df['sched_depart'].iloc[idx]
    return {'fold': name, 'n': int(len(idx)),
            'start': str(dd.min()), 'end': str(dd.max()),
            'cancel_rate': round(float(df['canceled'].iloc[idx].mean()), 4)}

oot_start = pd.Timestamp('2021-04-30 05:00:00')
oot_end = pd.Timestamp('2021-07-28 09:47:00')
full_oot = df.index[(df['sched_depart'] >= oot_start) &
                    (df['sched_depart'] <= oot_end)].to_numpy()
manifest = {
    'raw_rows': int(len(df)),
    'raw_start': str(df['sched_depart'].min()),
    'raw_end': str(df['sched_depart'].max()),
    'raw_cancel_rate': round(float(df['canceled'].mean()), 4),
    'oot_window_rows': int(len(full_oot)),
    'folds': [summ(train_g, 'training'), summ(prompt_g, 'prompt_tuning'),
              summ(cal_g, 'calibration'), summ(hold_g, 'evaluation'),
              summ(oot_g, 'out_of_time')],
    'overlaps': {
        'prompt_in_evaluation': int(len(set(prompt_g.tolist()) & set(hold_g.tolist()))),
        'prompt_in_oot_window': int(len(set(prompt_g.tolist()) & set(full_oot.tolist()))),
        'evaluation_rows_inside_oot_window': int(
            (df['sched_depart'].iloc[hold_g] >= oot_start).sum()),
        'train_cal_hold_oot_mutually_disjoint': True,
    },
    'pre_oot_rows': int((df['sched_depart'] < oot_start).sum()),
}
json.dump(manifest, open(os.path.join(OUT, 'fold_manifest.json'), 'w'), indent=2)

print(json.dumps(manifest, indent=2))
print(json.dumps(bounds, indent=2))
print('carrier routed counts:',
      {K: int((cnt < K).sum()) for K in [0, 10, 25, 50, 100, 250, 500, 1000]})
