"""Binance 자동매매 모듈.

이 모듈은 학습된 모델의 예측 방향(상승/하락)을 바탕으로
Binance에서 BTC/USDT 시장가 주문을 실행한다.

환경 변수 (또는 .env 파일):
    BINANCE_API_KEY     - Binance API 키
    BINANCE_API_SECRET  - Binance Secret 키
    BINANCE_TESTNET     - "true" 이면 테스트넷 사용 (기본: true)
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from binance.client import Client
from binance.exceptions import BinanceAPIException
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

load_dotenv()

SYMBOL = "BTCUSDT"
_KLINE_INTERVAL = Client.KLINE_INTERVAL_1DAY


@dataclass
class TradingConfig:
    """매매 설정."""

    symbol: str = SYMBOL
    # 예측 가격이 현재 가격 대비 이 비율 이상 오를 것으로 보이면 매수
    buy_threshold: float = 0.005   # 0.5%
    # 이 비율 이상 내릴 것으로 보이면 매도
    sell_threshold: float = 0.005  # 0.5%
    # 보유 USDT 잔고 중 매수에 사용할 비율 (0~1)
    order_size_ratio: float = 0.2
    # 테스트넷 여부 (실거래 전 반드시 True로 먼저 테스트)
    testnet: bool = field(default_factory=lambda: os.getenv("BINANCE_TESTNET", "true").lower() == "true")


def _make_client(testnet: bool) -> Client:
    api_key = os.getenv("BINANCE_API_KEY", "")
    api_secret = os.getenv("BINANCE_API_SECRET", "")
    if not api_key or not api_secret:
        raise EnvironmentError(
            "BINANCE_API_KEY / BINANCE_API_SECRET 환경 변수가 설정되지 않았습니다.\n"
            ".env 파일에 추가하거나 환경 변수로 내보내세요."
        )
    client = Client(api_key, api_secret, testnet=testnet)
    logger.info("Binance 클라이언트 연결 (%s)", "테스트넷" if testnet else "실거래")
    return client


def get_klines_df(client: Client, symbol: str = SYMBOL, limit: int = 60) -> pd.DataFrame:
    """Binance에서 일봉 OHLCV를 가져와 price(종가) 컬럼을 포함한 DataFrame을 반환한다.

    Parameters
    ----------
    client : Client
    symbol : str
    limit : int
        가져올 캔들 수 (피처 계산에 최소 30개 이상 권장)

    Returns
    -------
    pd.DataFrame
        컬럼: ['date', 'price', 'open', 'high', 'low', 'volume']
    """
    raw = client.get_klines(symbol=symbol, interval=_KLINE_INTERVAL, limit=limit)
    df = pd.DataFrame(raw, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_vol", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
    ])
    df["date"] = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.tz_localize(None).dt.normalize()
    df["price"] = df["close"].astype(float)
    for col in ("open", "high", "low", "volume"):
        df[col] = df[col].astype(float)
    return df[["date", "price", "open", "high", "low", "volume"]].sort_values("date").reset_index(drop=True)


def get_balances(client: Client, symbol: str = SYMBOL) -> tuple[float, float]:
    """현재 USDT와 BTC 잔고를 반환한다.

    Returns
    -------
    (usdt_free, btc_free)
    """
    info = client.get_account()
    balances = {b["asset"]: float(b["free"]) for b in info["balances"]}
    base_asset = symbol.replace("USDT", "")
    usdt = balances.get("USDT", 0.0)
    btc = balances.get(base_asset, 0.0)
    logger.info("잔고 - USDT: %.2f  %s: %.8f", usdt, base_asset, btc)
    return usdt, btc


def place_market_order(
    client: Client,
    side: str,          # "BUY" or "SELL"
    qty: float,
    symbol: str = SYMBOL,
    dry_run: bool = False,
) -> dict | None:
    """시장가 주문을 실행한다.

    Parameters
    ----------
    client : Client
    side : str
        "BUY" 또는 "SELL"
    qty : float
        주문 수량 (BTC 단위, 소수점 5자리까지)
    symbol : str
    dry_run : bool
        True이면 실제 주문 없이 로그만 출력

    Returns
    -------
    주문 결과 dict (dry_run=True면 None)
    """
    qty_str = f"{qty:.5f}"
    if dry_run:
        logger.info("[DRY-RUN] %s %s %s", side, qty_str, symbol)
        return None

    try:
        order = client.order_market(symbol=symbol, side=side, quantity=qty_str)
        logger.info(
            "주문 완료: %s %s %s | orderId=%s | status=%s",
            side, qty_str, symbol, order["orderId"], order["status"],
        )
        return order
    except BinanceAPIException as exc:
        logger.error("주문 실패: %s", exc)
        raise


def decide_signal(current_price: float, predicted_price: float, cfg: TradingConfig) -> str:
    """예측 가격과 현재 가격을 비교해 매매 신호를 반환한다.

    Returns
    -------
    "BUY" | "SELL" | "HOLD"
    """
    ratio = (predicted_price - current_price) / current_price
    if ratio >= cfg.buy_threshold:
        return "BUY"
    if ratio <= -cfg.sell_threshold:
        return "SELL"
    return "HOLD"


def run_once(
    cfg: TradingConfig | None = None,
    model_path: Path | None = None,
    dry_run: bool = True,
) -> dict:
    """모델을 불러오고 현재 Binance 데이터로 예측 → 주문 1회 실행.

    Parameters
    ----------
    cfg : TradingConfig | None
    model_path : Path | None
        저장된 모델 경로 (기본: models/btc_gbr.pkl)
    dry_run : bool
        True면 실제 주문 없이 신호만 반환

    Returns
    -------
    dict
        실행 결과: signal, current_price, predicted_price, order
    """
    # 지연 임포트 (순환 방지)
    from src.features import build_feat_df
    from src.model import load
    from src.notify import notify_trade, notify_error

    if cfg is None:
        cfg = TradingConfig()

    client = _make_client(cfg.testnet)

    # 피처 계산에 충분한 캔들 수 확보 (최소 30일)
    klines_df = get_klines_df(client, symbol=cfg.symbol, limit=60)
    feat_df = build_feat_df(klines_df, price_col="price")

    # 가장 최근 완성된 캔들 기준 (마지막 캔들은 미완성일 수 있으므로 -2)
    feat_row = feat_df.iloc[[-2]]
    current_price = float(feat_row["price"].iloc[0])

    model, scaler, feat_cols = load(model_path)
    from src.model import predict_next_price
    predicted_price = predict_next_price(feat_row, model, scaler, feat_cols)

    signal = decide_signal(current_price, predicted_price, cfg)
    logger.info(
        "현재가: %.2f USD | 예측가: %.2f USD | 변화율: %+.3f%% | 신호: %s",
        current_price,
        predicted_price,
        (predicted_price - current_price) / current_price * 100,
        signal,
    )

    order = None
    if signal == "BUY":
        usdt_free, _ = get_balances(client, cfg.symbol)
        buy_usdt = usdt_free * cfg.order_size_ratio
        qty = buy_usdt / current_price
        if qty > 0.00001:
            order = place_market_order(client, "BUY", qty, cfg.symbol, dry_run=dry_run)
        else:
            logger.warning("USDT 잔고 부족 (%.2f USDT → %.8f BTC) — 주문 스킵", usdt_free, qty)

    elif signal == "SELL":
        _, btc_free = get_balances(client, cfg.symbol)
        qty = btc_free * cfg.order_size_ratio
        if qty > 0.00001:
            order = place_market_order(client, "SELL", qty, cfg.symbol, dry_run=dry_run)
        else:
            logger.warning("BTC 잔고 부족 (%.8f BTC) — 주문 스킵", btc_free)

    notify_trade(
        signal=signal,
        current_price=current_price,
        predicted_price=predicted_price,
        order=order,
        testnet=cfg.testnet,
        dry_run=dry_run,
    )

    return {
        "signal": signal,
        "current_price": current_price,
        "predicted_price": predicted_price,
        "order": order,
    }
