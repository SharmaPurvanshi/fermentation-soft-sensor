"""Batch-level fault detection with unsupervised two-sample tests.

A faulty fermentation does not announce itself with a label: the sensors simply
stop looking like a normal run.  Each batch is therefore compared against a
reference set of normal batches with the same three tests used in my master's
thesis on drift detection, applied here to multivariate process data instead of
text embeddings.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import ks_2samp


def ks_score(ref: np.ndarray, new: np.ndarray) -> float:
    """Largest KS statistic across dimensions, with a Bonferroni-style view.

    Taking the maximum means one badly behaved sensor is enough to raise the
    score, which is what a process fault usually looks like.
    """
    return float(max(ks_2samp(ref[:, j], new[:, j]).statistic for j in range(ref.shape[1])))


def _median_bandwidth(a: np.ndarray, b: np.ndarray) -> float:
    sample = np.vstack([a, b])
    if len(sample) > 500:
        sample = sample[np.random.default_rng(0).choice(len(sample), 500, replace=False)]
    d = cdist(sample, sample)
    med = np.median(d[d > 0]) if (d > 0).any() else 1.0
    return float(med)


def mmd_score(ref: np.ndarray, new: np.ndarray) -> float:
    """Maximum mean discrepancy with an RBF kernel and the median heuristic."""
    gamma = 1.0 / (2 * _median_bandwidth(ref, new) ** 2 + 1e-12)
    kxx = np.exp(-gamma * cdist(ref, ref, "sqeuclidean")).mean()
    kyy = np.exp(-gamma * cdist(new, new, "sqeuclidean")).mean()
    kxy = np.exp(-gamma * cdist(ref, new, "sqeuclidean")).mean()
    return float(max(kxx + kyy - 2 * kxy, 0.0))


def energy_score(ref: np.ndarray, new: np.ndarray) -> float:
    """Energy distance: mean across-sample distance against within-sample distance."""
    return float(max(2 * cdist(ref, new).mean() - cdist(ref, ref).mean() - cdist(new, new).mean(), 0.0))


TESTS = {"ks": ks_score, "mmd": mmd_score, "energy": energy_score}


def score_batches(df: pd.DataFrame, batch_col: str, feature_cols: list[str],
                  reference_batches, max_rows: int = 400, seed: int = 0) -> pd.DataFrame:
    """Score every batch against the reference batches with all three tests.

    Features are standardised on the reference set alone, so that the test
    batches are judged against what normal operation looked like.
    """
    rng = np.random.default_rng(seed)
    ref_mask = df[batch_col].isin(list(reference_batches))
    mu = df.loc[ref_mask, feature_cols].mean()
    sd = df.loc[ref_mask, feature_cols].std().replace(0, 1.0)
    z = ((df[feature_cols] - mu) / sd).fillna(0.0)

    def subsample(a):
        return a if len(a) <= max_rows else a[rng.choice(len(a), max_rows, replace=False)]

    ref = subsample(z[ref_mask].to_numpy())
    rows = []
    for batch, idx in df.groupby(batch_col, sort=True).groups.items():
        new = subsample(z.loc[idx].to_numpy())
        row = {"batch": batch, "is_reference": bool(ref_mask.loc[idx].all())}
        for name, fn in TESTS.items():
            row[name] = fn(ref, new)
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate(scored: pd.DataFrame, faulty_batches) -> pd.DataFrame:
    """How well each test separates faulty batches from normal ones (AUROC)."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    truth = scored["batch"].isin(list(faulty_batches)).astype(int)
    if truth.nunique() < 2:
        raise ValueError("Need both faulty and normal batches to evaluate.")
    return pd.DataFrame([
        {"test": name, "auroc": roc_auc_score(truth, scored[name]),
         "average_precision": average_precision_score(truth, scored[name])}
        for name in TESTS
    ]).sort_values("auroc", ascending=False).reset_index(drop=True)
