"""CoinGecko에서 BTC 가격 시계열을 받아 data/raw에 저장한다(캐시)."""

from __future__ import annotations

import argparse
import logging

from src.data import get_btc_usd_price_df

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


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
    price_df, cache_path = get_btc_usd_price_df(days=days, force_refresh=args.force)

    print(f"저장 경로: {cache_path}")
    print(f"행 개수: {len(price_df)}")
    print(price_df.tail(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
