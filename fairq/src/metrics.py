"""Performance and group-fairness metrics (trimmed from clamp_rt/src/utils/metrics.py)."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def _np(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def diverged(y_score) -> bool:
    """True if the model produced any non-finite score."""
    return not bool(np.isfinite(_np(y_score).ravel().astype(float)).all())


def auc_roc(y_true, y_score) -> float:
    """AUC-ROC; NaN when only one label class is present (AUC is undefined)."""
    y_true = _np(y_true).ravel()
    y_score = _np(y_score).ravel().astype(float)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def accuracy(y_true, y_score, threshold: float = 0.5, mask=None) -> float:
    y_true = _np(y_true).ravel()
    y_score = _np(y_score).ravel().astype(float)
    if mask is not None:
        m = _np(mask).ravel().astype(bool)
        y_true, y_score = y_true[m], y_score[m]
    if len(y_true) == 0:
        return float("nan")
    return float(((y_score >= threshold).astype(int) == y_true).mean())


def demographic_parity_difference(y_score, sensitive, threshold: float = 0.5) -> float:
    """|P(yhat=1 | S=0) - P(yhat=1 | S=1)| with yhat = 1[score >= threshold]."""
    v = (_np(y_score).ravel().astype(float) >= threshold).astype(float)
    s = _np(sensitive).ravel()
    m0, m1 = s == 0, s == 1
    if m0.sum() == 0 or m1.sum() == 0:
        return float("nan")
    return float(abs(v[m0].mean() - v[m1].mean()))


def equalized_odds(y_true, y_score, sensitive, threshold: float = 0.5) -> float:
    """max(|TPR gap|, |FPR gap|) between the two sensitive groups."""
    y_true = _np(y_true).ravel()
    y_pred = (_np(y_score).ravel().astype(float) >= threshold).astype(int)
    s = _np(sensitive).ravel()

    def rate(group, label):
        m = (y_true == label) & group
        return float(y_pred[m].mean()) if m.sum() > 0 else float("nan")

    gaps = []
    for label in (1, 0):
        r0, r1 = rate(s == 0, label), rate(s == 1, label)
        if np.isnan(r0) or np.isnan(r1):
            return float("nan")
        gaps.append(abs(r0 - r1))
    return float(max(gaps))


def auc_roc_group(y_true, y_score, sensitive, group) -> float:
    """AUC on one sensitive group; NaN if the group is empty or single-class."""
    s = _np(sensitive).ravel()
    m = s == group
    if m.sum() == 0:
        return float("nan")
    return auc_roc(_np(y_true).ravel()[m], _np(y_score).ravel()[m])


def fairness_report(y_true, y_score, sensitive, threshold: float = 0.5) -> dict:
    """All quantities the premise experiment reports for one pooled test set."""
    y_true = _np(y_true).ravel()
    y_score = _np(y_score).ravel().astype(float)
    s = _np(sensitive).ravel()
    if diverged(y_score):
        keys = ["auc", "acc", "dpd", "eo", "acc_g0", "acc_g1", "auc_g0", "auc_g1"]
        return {**{k: float("nan") for k in keys}, "diverged": True}
    return {
        "diverged": False,
        "n_test": int(len(y_true)),
        "n_test_g0": int((s == 0).sum()),
        "n_test_g1": int((s == 1).sum()),
        "auc": auc_roc(y_true, y_score),
        "acc": accuracy(y_true, y_score, threshold),
        "dpd": demographic_parity_difference(y_score, s, threshold),
        "eo": equalized_odds(y_true, y_score, s, threshold),
        "acc_g0": accuracy(y_true, y_score, threshold, mask=(s == 0)),
        "acc_g1": accuracy(y_true, y_score, threshold, mask=(s == 1)),
        "auc_g0": auc_roc_group(y_true, y_score, s, 0),
        "auc_g1": auc_roc_group(y_true, y_score, s, 1),
    }
