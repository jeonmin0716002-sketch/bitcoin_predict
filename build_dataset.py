"""Supervised 데이터셋(horizon=1)을 생성해 data/processed에 저장한다.

입력: data/raw/*.csv (CoinGecko BTC 가격)
출력: data/processed/btc_features_h1.csv
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.data import get_btc_usd_price_df
from src.features import build_feat_df

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _parse_days(days_s: str):
    if days_s.strip().lower() == "max":
        return "max"
    return int(days_s)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", default="365", help="조회 기간(정수 또는 'max')")
    parser.add_argument("--force", action="store_true", help="캐시 무시하고 새로 받기")
    args = parser.parse_args()

    days = _parse_days(args.days)
    price_df, _ = get_btc_usd_price_df(days=days, force_refresh=args.force)

    feat_df = build_feat_df(price_df, price_col="price")
    feat_df = feat_df.sort_values("date").reset_index(drop=True)

    # horizon=1: 오늘 피처 → 내일 가격 (타깃은 미래값이므로 shift(-1))
    ds_df = pd.DataFrame(
        {
            "date": feat_df["date"],
            "base_price": feat_df["price"].astype(float),
            "tgt_price": feat_df["price"].shift(-1).astype(float),
        }
    )

    feat_cols = [
        "ret_log", "sma_7", "sma_14", "ema_12", "ema_26",
        "vol_14", "rsi_14", "macd", "macd_signal", "macd_hist",
    ]
    for col in feat_cols:
        ds_df[col] = feat_df[col].astype(float)

    ds_df = ds_df.dropna().sort_values("date").reset_index(drop=True)

    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "btc_features_h1.csv"
    ds_df.to_csv(out_path, index=False)

    logger.info("저장: %s  shape=%s", out_path, ds_df.shape)
    print(ds_df.tail(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
