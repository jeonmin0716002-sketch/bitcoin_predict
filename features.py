"""피처 엔지니어링 모듈(교육용).

주의: 이 프로젝트는 교육용이며 투자 조언/매매 추천 목적이 아니다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def calc_log_return(price_s: pd.Series) -> pd.Series:
    """로그 수익률을 계산한다.

    - ret_log[t] = log(price[t]) - log(price[t-1])
    - 첫 행은 NaN이 된다.
    """

    price_s = price_s.astype(float)
    return np.log(price_s).diff()


def calc_sma(price_s: pd.Series, win_n: int) -> pd.Series:
    """단순 이동평균(SMA)을 계산한다."""

    price_s = price_s.astype(float)
    return price_s.rolling(window=win_n, min_periods=win_n).mean()


def calc_ema(price_s: pd.Series, span_n: int) -> pd.Series:
    """지수 이동평균(EMA)을 계산한다."""

    price_s = price_s.astype(float)
    return price_s.ewm(span=span_n, adjust=False).mean()


def calc_volatility(ret_s: pd.Series, win_n: int) -> pd.Series:
    """변동성(롤링 표준편차)을 계산한다.

    - ret_s는 보통 로그수익률(ret_log)처럼 '수익률' 계열을 넣는다.
    """

    ret_s = ret_s.astype(float)
    return ret_s.rolling(window=win_n, min_periods=win_n).std(ddof=0)


def calc_rsi(price_s: pd.Series, win_n: int = 14) -> pd.Series:
    """RSI(Relative Strength Index)를 계산한다. (REF-RSI)

    - 위키피디아 정의를 따라 Wilder의 smoothing(RMA)에 해당하는 ewm(alpha=1/n)을 사용한다.
    - 값 범위: 0~100
    """

    # RSI 계산 (REF-RSI)
    price_s = price_s.astype(float)
    delta_s = price_s.diff()
    gain_s = delta_s.clip(lower=0.0)
    loss_s = (-delta_s).clip(lower=0.0)

    avg_gain_s = gain_s.ewm(alpha=1.0 / win_n, adjust=False).mean()
    avg_loss_s = loss_s.ewm(alpha=1.0 / win_n, adjust=False).mean()

    rs_s = avg_gain_s / avg_loss_s
    rsi_s = 100.0 - (100.0 / (1.0 + rs_s))

    # 특수 케이스 처리
    # - avg_loss=0, avg_gain>0: RSI=100
    # - avg_gain=0, avg_loss>0: RSI=0
    # - 둘 다 0: RSI=50 (완전 횡보)
    loss0_m = avg_loss_s == 0.0
    gain0_m = avg_gain_s == 0.0
    rsi_s = rsi_s.mask(loss0_m & ~gain0_m, 100.0)
    rsi_s = rsi_s.mask(~loss0_m & gain0_m, 0.0)
    rsi_s = rsi_s.mask(loss0_m & gain0_m, 50.0)
    return rsi_s


def calc_macd(price_s: pd.Series, fast_n: int = 12, slow_n: int = 26, signal_n: int = 9) -> pd.DataFrame:
    """MACD를 계산한다. (REF-MACD)

    Returns
    -------
    macd_df : pd.DataFrame
        ['macd', 'macd_signal', 'macd_hist']
    """

    # MACD 계산 (REF-MACD)
    price_s = price_s.astype(float)
    fast_ema_s = calc_ema(price_s, span_n=fast_n)
    slow_ema_s = calc_ema(price_s, span_n=slow_n)

    macd_s = fast_ema_s - slow_ema_s
    macd_signal_s = macd_s.ewm(span=signal_n, adjust=False).mean()
    macd_hist_s = macd_s - macd_signal_s

    return pd.DataFrame(
        {
            "macd": macd_s,
            "macd_signal": macd_signal_s,
            "macd_hist": macd_hist_s,
        }
    )


def build_basic_feat_df(price_df: pd.DataFrame, price_col: str = "price") -> pd.DataFrame:
    """기본 피처(log_return, SMA/EMA)를 만든 데이터프레임을 반환한다."""

    feat_df = price_df.copy()
    price_s = feat_df[price_col]

    feat_df["ret_log"] = calc_log_return(price_s)
    feat_df["sma_7"] = calc_sma(price_s, win_n=7)
    feat_df["sma_14"] = calc_sma(price_s, win_n=14)
    feat_df["ema_12"] = calc_ema(price_s, span_n=12)
    feat_df["ema_26"] = calc_ema(price_s, span_n=26)

    return feat_df


def build_feat_df(price_df: pd.DataFrame, price_col: str = "price") -> pd.DataFrame:
    """수업용 전체 피처를 만든 데이터프레임을 반환한다."""

    feat_df = build_basic_feat_df(price_df, price_col=price_col)
    price_s = feat_df[price_col]

    feat_df["vol_14"] = calc_volatility(feat_df["ret_log"], win_n=14)
    feat_df["rsi_14"] = calc_rsi(price_s, win_n=14)

    macd_df = calc_macd(price_s, fast_n=12, slow_n=26, signal_n=9)
    feat_df["macd"] = macd_df["macd"]
    feat_df["macd_signal"] = macd_df["macd_signal"]
    feat_df["macd_hist"] = macd_df["macd_hist"]

    return feat_df
