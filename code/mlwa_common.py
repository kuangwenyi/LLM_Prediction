"""Shared constants and helpers for the MLWA cost-sensitive architecture audit.

Every number reported in the manuscript and the online supplement is produced by
one of the numbered scripts in this directory using the helpers below, so the
cost definition, the threshold, the ECE binning rule and the bootstrap machinery
cannot drift between tables, figures and prose.
"""
import json
import os

import numpy as np

# ----------------------------------------------------------------- economics --
C_FP = 35.0      # cost of intervening on a shipment that would not have cancelled
C_FN = 350.0     # cost of releasing a shipment the carrier then cancels
P_STAR = C_FP / (C_FP + C_FN)          # 0.0909090909...
# LLM inference cost = $1.80 per 1,000 shipments.  ACTUAL BILLED figure from the
# GPT-4o API at launch list pricing ($5.00/MTok in, $15.00/MTok out) x the billed
# request envelope (~330 input tokens incl. request/JSON-formatting overhead + ~9
# output tokens).  NOTE: a re-tokenization of the visible prompt (~283 tokens)
# undercounts the billed overhead and gives ~$1.55; the *billed* cost is $1.80.
# The billed input includes request overhead, so it exceeds a re-tokenization of
# the visible prompt (~283 tokens).
LLM_INFER_1K = 1.80                    # USD of API spend per 1,000 shipments (billed)

# ----------------------------------------------------------------- filesystem --
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get('MLWA_ROOT', os.path.abspath(os.path.join(HERE, '..')))
INP = os.path.join(ROOT, 'inputs')
TAB = os.path.join(ROOT, 'tables')
FIG = os.path.join(ROOT, 'figures')
OUTD = os.path.join(ROOT, 'outputs')
for _d in (TAB, FIG, OUTD):
    os.makedirs(_d, exist_ok=True)


# ---------------------------------------------------------------- cost / policy --
def action(p, t=P_STAR):
    """Deployed threshold rule a_i = 1{p_i >= t}."""
    return (np.asarray(p) >= t).astype(int)


def cost1k(p, y, t=P_STAR, c_fp=C_FP, c_fn=C_FN):
    """Realised misclassification cost per 1,000 instances at threshold t."""
    y = np.asarray(y)
    a = action(p, t)
    fp = int(((a == 1) & (y == 0)).sum())
    fn = int(((a == 0) & (y == 1)).sum())
    return float((c_fp * fp + c_fn * fn) / len(y) * 1000.0)


def cost1k_actions(a, y, c_fp=C_FP, c_fn=C_FN):
    """Realised cost per 1,000 for an explicit action vector (no threshold)."""
    y, a = np.asarray(y), np.asarray(a).astype(int)
    fp = int(((a == 1) & (y == 0)).sum())
    fn = int(((a == 0) & (y == 1)).sum())
    return float((c_fp * fp + c_fn * fn) / len(y) * 1000.0)


def flag_all_1k(y, c_fp=C_FP):
    y = np.asarray(y)
    return float(c_fp * (y == 0).sum() / len(y) * 1000.0)


def flag_none_1k(y, c_fn=C_FN):
    y = np.asarray(y)
    return float(c_fn * (y == 1).sum() / len(y) * 1000.0)


# ------------------------------------------------------------------ calibration --
def ece_equal_width(p, y, bins=10):
    """Expected calibration error over `bins` equal-width probability bins."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    e = 0.0
    for i in range(bins):
        hi = edges[i + 1] + (1e-9 if i == bins - 1 else 0.0)
        m = (p >= edges[i]) & (p < hi)
        if m.sum() == 0:
            continue
        e += abs(p[m].mean() - y[m].mean()) * m.sum() / len(p)
    return float(e)


def ece_quantile(p, y, bins=10):
    """Expected calibration error over `bins` equal-count (quantile) bins.

    Ties are kept in a single bin, so a discrete score lattice yields fewer than
    `bins` non-empty bins rather than an arbitrary split of a tie group.
    """
    p, y = np.asarray(p, float), np.asarray(y, float)
    order = np.argsort(p, kind='stable')
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    e = 0.0
    for i in range(len(edges) - 1):
        hi = edges[i + 1] + (1e-12 if i == len(edges) - 2 else 0.0)
        m = (p >= edges[i]) & (p < hi)
        if m.sum() == 0:
            continue
        e += abs(p[m].mean() - y[m].mean()) * m.sum() / len(p)
    del order
    return float(e)


# -------------------------------------------------------------------- bootstrap --
def bootstrap_index_matrix(n, B, seed):
    """One resample-index matrix shared by every architecture (paired bootstrap)."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(B, n))


def paired_auc_gap_ci(y, p_a, p_b, B=2000, seed=12345):
    """Paired-bootstrap point estimate and 95% CI for AUC(p_a) - AUC(p_b)."""
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    idx = bootstrap_index_matrix(len(y), B, seed)
    point = roc_auc_score(y, p_a) - roc_auc_score(y, p_b)
    boot = np.empty(B)
    for i in range(B):
        j = idx[i]
        yy = y[j]
        if yy.min() == yy.max():
            boot[i] = np.nan
            continue
        boot[i] = roc_auc_score(yy, p_a[j]) - roc_auc_score(yy, p_b[j])
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return float(point), float(lo), float(hi)


# ------------------------------------------------------------------ formatting --
def usd(x, sign=False):
    if not np.isfinite(x):
        return '—'
    s = '+' if (sign and x > 0) else ''
    if x < 0:
        return f'-${-x:,.0f}'
    return f'{s}${x:,.0f}'


def pct(x, decimals=1):
    return f'{x * 100:.{decimals}f}%'


def dump_json(obj, name, where=None):
    path = os.path.join(where or OUTD, name)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2, default=float)
    return path
