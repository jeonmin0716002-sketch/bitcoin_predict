"""BTC/USD 가격 데이터 수집 모듈."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import requests

logger = logging.getLogger(__name__)

_CACHE_DIR = Path("data/raw")
_API_URL = "https://api.coingecko.com/api/v3/coins/bitcoin/market_chart"


def get_btc_usd_price_df(
    days: int | str = 365,
    force_refresh: bool = False,
) -> tuple[pd.DataFrame, Path]:
    """CoinGecko에서 BTC/USD 일별 종가를 가져온다.

    Parameters
    ----------
    days : int | str
        조회 기간 (정수 또는 'max')
    force_refresh : bool
        True면 캐시를 무시하고 새로 받는다.

    Returns
    -------
    price_df : pd.DataFrame
        컬럼: ['date', 'price']
    cache_path : Path
        저장된 CSV 경로
    """
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = _CACHE_DIR / f"btc_usd_{days}d.csv"

    if cache_path.exists() and not force_refresh:
        logger.info("캐시 로드: %s", cache_path)
        price_df = pd.read_csv(cache_path, parse_dates=["date"])
        return price_df, cache_path

    logger.info("CoinGecko API 호출 (days=%s)", days)
    params = {
        "vs_currency": "usd",
        "days": str(days),
        "interval": "daily",
    }
    resp = requests.get(_API_URL, params=params, timeout=30)
    resp.raise_for_status()

    raw_json = resp.json()
    price_rows = raw_json["prices"]

    price_df = pd.DataFrame(price_rows, columns=["ts_ms", "price"])
    price_df["date"] = pd.to_datetime(price_df["ts_ms"], unit="ms", utc=True)
    price_df["date"] = price_df["date"].dt.tz_convert(None).dt.normalize()
    price_df = price_df.sort_values("date")
    price_df = price_df.groupby("date", as_index=False)["price"].last()
    price_df = price_df[["date", "price"]].reset_index(drop=True)

    price_df.to_csv(cache_path, index=False)
    logger.info("캐시 저장: %s (%d rows)", cache_path, len(price_df))

    return price_df, cache_path
