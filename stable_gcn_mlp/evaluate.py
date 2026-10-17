"""Metrics on the raw demand scale, plus the diagnostic denominators.

``mape`` is the aggregate wMAPE of the original code (sum |e| / sum |y|), which is
robust to the many exact zeros in this dataset.  ``r2`` is computed on raw values.
Two views are reported everywhere:

* ``*_all``  : all 225 cells (comparable with the original tables)
* ``*_active``: cells that have any demand in the evaluation period (honest view --
  roughly half of the grid is structurally empty, and a model that predicts 0 there
  inflates the all-cell R^2)
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def wmape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    denom = float(np.abs(y_true).sum())
    if denom < 1e-12:
        return 0.0
    return float(np.abs(y_true - y_pred).sum() / denom * 100.0)


def shape_quality(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """``rho^2``: the squared Pearson correlation, i.e. *scale-invariant'' R^2.

    This is the metric to use whenever the two quantities being compared can differ by
    a constant factor -- most importantly for zero-shot transfer, where the model has
    never seen the target city's demand magnitude, so its output scale is arbitrary by
    construction.  ``rho^2`` asks only "did it get the pattern right", and it is exactly
    the R^2 that an optimal affine recalibration ``a * y_pred + b`` could achieve.

    Reporting plain R^2 there is actively misleading: if ``r = std(pred)/std(true)``,

        R^2 = rho^2 * (2r - r^2)

    which for r=0.37 gives R^2 ~= 0.51 * rho^2 -- i.e. a *better-shaped* prediction can
    score a *worse* R^2 purely because it is under-scaled.  We verify this identity in
    ``tests/test_invariants.py``.
    """
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    n = min(len(y_true), len(y_pred))
    if n < 2:
        return float("nan")
    yt, yp = y_true[:n], y_pred[:n]
    if yt.std() < 1e-12 or yp.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(yt, yp)[0, 1] ** 2)


def scale_ratio(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """``r = std(pred) / std(true)``.  1.0 means the output scale is already right."""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    n = min(len(y_true), len(y_pred))
    if n < 2:
        return float("nan")
    s = y_true[:n].std()
    return float(y_pred[:n].std() / s) if s > 1e-12 else float("nan")


def fit_affine(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Least-squares ``(a, b)`` minimising ``||a*y_pred + b - y_true||``.

    Fit this on a **validation** split and apply it to the test split: that is a
    legitimate, leak-free recalibration of a zero-shot model, and it is the honest way
    to ask "how good is the transferred prior, allowing one scalar correction?".
    Fitting on the test split only measures ``rho^2`` and is *not* a usable procedure.
    """
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    design = np.column_stack([y_pred, np.ones_like(y_pred)])
    coef, *_ = np.linalg.lstsq(design, y_true, rcond=None)
    return coef


def apply_affine(coef: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return coef[0] * y_pred + coef[1]


def affine_recalibrated_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """R^2 after fitting the single best ``a * y_pred + b`` (least squares).

    Evaluated on the same points, this equals ``rho^2``; we compute it separately so the
    equivalence is a checked property rather than an assumption.  When the pair
    (a, b) is fitted on a *validation* split it becomes a legitimate, leak-free
    recalibration of a zero-shot model -- the recommended way to report
    "how good is the transferred prior, after allowing one scalar correction".
    """
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    n = min(len(y_true), len(y_pred))
    if n < 2:
        return float("nan")
    yt, yp = y_true[:n], y_pred[:n]
    design = np.column_stack([yp, np.ones_like(yp)])
    coef, *_ = np.linalg.lstsq(design, yt, rcond=None)
    resid = yt - design @ coef
    ss_tot = float(((yt - yt.mean()) ** 2).sum())
    if ss_tot < 1e-12:
        return float("nan")
    return float(1.0 - (resid**2).sum() / ss_tot)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    n = min(len(y_true), len(y_pred))
    if n == 0:
        return {"mae": float("nan"), "rmse": float("nan"), "r2": float("nan"), "mape": float("nan"), "n": 0}
    yt, yp = y_true[:n], y_pred[:n]
    err = yt - yp
    mae = float(np.abs(err).mean())
    rmse = float(np.sqrt((err**2).mean()))
    ss_res = float((err**2).sum())
    ss_tot = float(((yt - yt.mean()) ** 2).sum())
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan")
    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "mape": wmape(yt, yp),
        # scale diagnostics: r2 can look bad purely because the prediction is under-scaled
        "shape_quality": shape_quality(yt, yp),
        "scale_ratio": scale_ratio(yt, yp),
        "r2_affine": affine_recalibrated_r2(yt, yp),
        "n": int(n),
    }


def evaluate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    active_mask: Optional[np.ndarray] = None,
    max_predict_value: float = 2e5,
    clip: bool = True,
) -> Dict[str, float]:
    """Clip to a physical range (optional), then score; also on active cells only.

    ``clip=False`` is used for zero-shot transfer numbers, where the raw output scale is
    arbitrary and clipping would silently alter the scale diagnostics.
    """
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if clip:
        y_pred = np.clip(y_pred, 0.0, float(max_predict_value))
    y_true = np.asarray(y_true, dtype=np.float64)
    flat_true = y_true.reshape(-1)
    flat_pred = y_pred.reshape(-1)
    out = {f"{k}_all": v for k, v in metrics(flat_true, flat_pred).items()}

    if active_mask is not None and flat_true.size:
        mask = np.asarray(active_mask, dtype=bool).reshape(-1)
        if mask.size == y_true.shape[-1]:
            full = np.tile(mask, int(flat_true.size // mask.size))
            if full.size == flat_true.size:
                out.update({f"{k}_active": v for k, v in metrics(flat_true[full], flat_pred[full]).items()})
    return out
