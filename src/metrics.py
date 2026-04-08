"""평가 지표 모듈."""

from __future__ import annotations

import numpy as np


def _to_1d_arr(y) -> np.ndarray:
    return np.asarray(y, dtype=float).reshape(-1)


def mae(true_y, pred_y) -> float:
    """MAE (Mean Absolute Error)."""
    return float(np.mean(np.abs(_to_1d_arr(true_y) - _to_1d_arr(pred_y))))


def rmse(true_y, pred_y) -> float:
    """RMSE (Root Mean Squared Error)."""
    return float(np.sqrt(np.mean((_to_1d_arr(true_y) - _to_1d_arr(pred_y)) ** 2)))


def mape(true_y, pred_y) -> float:
    """MAPE (Mean Absolute Percentage Error), 퍼센트 단위 반환."""
    true_arr = _to_1d_arr(true_y)
    pred_arr = _to_1d_arr(pred_y)
    nonzero_m = true_arr != 0.0
    if not np.any(nonzero_m):
        return float("nan")
    return float(np.mean(np.abs((true_arr[nonzero_m] - pred_arr[nonzero_m]) / true_arr[nonzero_m]) * 100.0))


def direction_acc(base_y, true_y, pred_y) -> float:
    """방향성 정확도: sign(true - base) == sign(pred - base) 비율."""
    base_arr = _to_1d_arr(base_y)
    true_arr = _to_1d_arr(true_y)
    pred_arr = _to_1d_arr(pred_y)
    if not (len(base_arr) == len(true_arr) == len(pred_arr)):
        raise ValueError("base_y/true_y/pred_y 길이가 같아야 합니다.")
    return float(np.mean(np.sign(true_arr - base_arr) == np.sign(pred_arr - base_arr)))
