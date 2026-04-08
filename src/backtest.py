"""시계열 분할(backtest)과 베이스라인 예측."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class SplitCfg:
    """시계열 분할 설정."""

    n_splits: int = 5
    test_size: int = 30
    min_train_size: int = 200


def make_ts_splits(n_obs: int, cfg: SplitCfg) -> list[tuple[slice, slice]]:
    """시간 순서를 유지하는 expanding window 분할을 만든다.

    랜덤 셔플 금지: 학습 구간은 점점 길어지고, 테스트는 고정 길이.
    """
    if n_obs <= 0:
        raise ValueError("n_obs는 양수여야 합니다.")

    splits: list[tuple[slice, slice]] = []
    train_end = cfg.min_train_size

    for _ in range(cfg.n_splits):
        test_start = train_end
        test_end = test_start + cfg.test_size
        if test_end > n_obs:
            break

        splits.append((slice(0, train_end), slice(test_start, test_end)))
        train_end = test_end

    if not splits:
        raise ValueError("분할을 만들 수 없습니다. 데이터 길이/설정을 확인하세요.")

    return splits


def backtest_baselines(
    ds_df: pd.DataFrame,
    split_cfg: SplitCfg | None = None,
    ma_win: int = 7,
) -> pd.DataFrame:
    """naive / moving average 베이스라인을 시계열 분할로 평가한다.

    Parameters
    ----------
    ds_df : pd.DataFrame
        필수 컬럼: ['date', 'base_price', 'tgt_price']
    split_cfg : SplitCfg | None
        분할 설정
    ma_win : int
        moving average 윈도우 길이(일)

    Returns
    -------
    pred_df : pd.DataFrame
        컬럼: ['split_id', 'model', 'date', 'base_price', 'true_y', 'pred_y']
    """
    miss_cols = {"date", "base_price", "tgt_price"} - set(ds_df.columns)
    if miss_cols:
        raise ValueError(f"ds_df에 필요한 컬럼이 없습니다: {sorted(miss_cols)}")

    if split_cfg is None:
        split_cfg = SplitCfg()

    ds_df = ds_df.sort_values("date").reset_index(drop=True)

    base_s = ds_df["base_price"].astype(float)
    true_s = ds_df["tgt_price"].astype(float)
    naive_pred_s = base_s.copy()
    ma_pred_s = base_s.rolling(window=ma_win, min_periods=ma_win).mean()

    splits = make_ts_splits(len(ds_df), cfg=split_cfg)

    out_rows: list[pd.DataFrame] = []
    for split_id, (_, test_sl) in enumerate(splits):
        test_df = ds_df.iloc[test_sl].copy()

        for model_name, pred_s in [("naive", naive_pred_s), (f"ma_{ma_win}", ma_pred_s)]:
            out_rows.append(
                pd.DataFrame(
                    {
                        "split_id": split_id,
                        "model": model_name,
                        "date": test_df["date"].values,
                        "base_price": test_df["base_price"].astype(float).values,
                        "true_y": true_s.iloc[test_sl].values,
                        "pred_y": pred_s.iloc[test_sl].values,
                    }
                )
            )

    pred_df = pd.concat(out_rows, ignore_index=True)
    pred_df = pred_df.dropna().sort_values(["split_id", "model", "date"]).reset_index(drop=True)
    return pred_df
