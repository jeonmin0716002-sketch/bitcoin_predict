"""모델 학습 스크립트.

사용법:
    python train.py
    python train.py --days max --train_ratio 0.85 --model_path models/btc_gbr.pkl
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.data import get_btc_usd_price_df
from src.features import build_feat_df
from src.metrics import direction_acc, mae, mape, rmse
from src.model import FEAT_COLS, train

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _parse_days(days_s: str):
    if days_s.strip().lower() == "max":
        return "max"
    return int(days_s)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default=None, help="처리된 CSV 경로 (없으면 API에서 직접 받음)")
    parser.add_argument("--days", default="max", help="API 직접 호출 시 조회 기간")
    parser.add_argument("--force", action="store_true", help="캐시 무시")
    parser.add_argument("--train_ratio", type=float, default=0.8, help="학습 비율 (시계열 순서 유지)")
    parser.add_argument("--model_path", default=None, help="모델 저장 경로")
    args = parser.parse_args()

    # 데이터 로드
    if args.data_path:
        data_path = Path(args.data_path)
        if not data_path.exists():
            raise FileNotFoundError(f"데이터셋이 없습니다: {data_path}")
        ds_df = pd.read_csv(data_path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    else:
        days = _parse_days(args.days)
        price_df, _ = get_btc_usd_price_df(days=days, force_refresh=args.force)
        feat_df = build_feat_df(price_df, price_col="price").sort_values("date").reset_index(drop=True)
        ds_df = pd.DataFrame(
            {
                "date": feat_df["date"],
                "base_price": feat_df["price"].astype(float),
                "tgt_price": feat_df["price"].shift(-1).astype(float),
            }
        )
        for col in FEAT_COLS:
            ds_df[col] = feat_df[col].astype(float)
        ds_df = ds_df.dropna().reset_index(drop=True)

    # 시계열 순서대로 분할 (랜덤 셔플 금지)
    n_train = int(len(ds_df) * args.train_ratio)
    train_df = ds_df.iloc[:n_train]
    val_df = ds_df.iloc[n_train:].dropna(subset=FEAT_COLS + ["tgt_price"])

    logger.info(
        "학습 구간: %d rows  (%s ~ %s)",
        len(train_df),
        train_df["date"].min().date(),
        train_df["date"].max().date(),
    )
    logger.info(
        "검증 구간: %d rows  (%s ~ %s)",
        len(val_df),
        val_df["date"].min().date(),
        val_df["date"].max().date(),
    )

    model_path = Path(args.model_path) if args.model_path else None
    model, scaler = train(train_df, model_path=model_path)

    # 검증 지표
    if len(val_df) > 0:
        X_val = scaler.transform(val_df[FEAT_COLS].values)
        pred_y = model.predict(X_val)
        true_y = val_df["tgt_price"].values
        base_y = val_df["base_price"].values

        logger.info("─── 검증 지표 ───────────────────────")
        logger.info("MAE:      %.2f USD", mae(true_y, pred_y))
        logger.info("RMSE:     %.2f USD", rmse(true_y, pred_y))
        logger.info("MAPE:     %.4f%%", mape(true_y, pred_y))
        logger.info("방향성 정확도: %.4f", direction_acc(base_y, true_y, pred_y))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
