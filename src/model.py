"""GradientBoosting 모델 학습/저장/추론 모듈."""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

FEAT_COLS: list[str] = [
    "ret_log",
    "sma_7",
    "sma_14",
    "ema_12",
    "ema_26",
    "vol_14",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_hist",
]

_DEFAULT_MODEL_PATH = Path("models/btc_gbr.pkl")


def train(
    train_df: pd.DataFrame,
    model_path: Path | None = None,
) -> tuple[GradientBoostingRegressor, StandardScaler]:
    """GradientBoostingRegressor를 학습하고 저장한다.

    Parameters
    ----------
    train_df : pd.DataFrame
        build_dataset.py로 생성한 피처 데이터셋 (학습 구간)
    model_path : Path | None
        저장 경로 (기본: models/btc_gbr.pkl)

    Returns
    -------
    model, scaler
    """
    df = train_df.dropna(subset=FEAT_COLS + ["tgt_price"]).copy()
    X = df[FEAT_COLS].values
    y = df["tgt_price"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        random_state=42,
    )
    model.fit(X_scaled, y)
    logger.info("학습 완료: %d 샘플, %d 피처", len(y), len(FEAT_COLS))

    save_path = model_path or _DEFAULT_MODEL_PATH
    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "scaler": scaler, "feat_cols": FEAT_COLS}, save_path)
    logger.info("모델 저장: %s", save_path)

    return model, scaler


def load(
    model_path: Path | None = None,
) -> tuple[GradientBoostingRegressor, StandardScaler, list[str]]:
    """저장된 모델을 불러온다."""
    load_path = model_path or _DEFAULT_MODEL_PATH
    if not load_path.exists():
        raise FileNotFoundError(f"모델 파일이 없습니다: {load_path}  →  먼저 train.py 실행")
    bundle = joblib.load(load_path)
    return bundle["model"], bundle["scaler"], bundle["feat_cols"]


def predict_next_price(
    feat_row: pd.DataFrame,
    model: GradientBoostingRegressor,
    scaler: StandardScaler,
    feat_cols: list[str],
) -> float:
    """피처 1행(최신 데이터)에서 다음날 종가를 예측한다."""
    X = feat_row[feat_cols].values
    X_scaled = scaler.transform(X)
    return float(model.predict(X_scaled)[0])
