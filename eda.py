"""EDA 스크립트: BTC 가격 추세 및 수익률 분포 시각화."""

from __future__ import annotations

import argparse
import logging
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="Unable to import Axes3D.*", category=UserWarning)

import matplotlib.pyplot as plt
import numpy as np

from src.data import get_btc_usd_price_df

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

    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / "eda_price.png"
    plt.figure(figsize=(10, 5))
    plt.plot(price_df["date"], price_df["price"], linewidth=1.5)
    plt.title("BTC Price Trend (USD, daily)")
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    logger.info("저장: %s", out_path)

    ret_s = np.log(price_df["price"]).diff().dropna()
    ret_out_path = out_dir / "eda_returns.png"
    plt.figure(figsize=(8, 5))
    plt.hist(ret_s, bins=60, alpha=0.85)
    plt.title("BTC Daily Log Return Distribution")
    plt.xlabel("Log return")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(ret_out_path, dpi=150)
    plt.close()
    logger.info("저장: %s", ret_out_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
