"""베이스라인(naive, moving average) 평가 스크립트.

입력:  data/processed/btc_features_h1.csv
출력:  outputs/baseline_metrics.csv
       outputs/baseline_plot.png
"""

from __future__ import annotations

import argparse
import logging
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="Unable to import Axes3D.*", category=UserWarning)

import matplotlib.pyplot as plt
import pandas as pd

from src.backtest import SplitCfg, backtest_baselines
from src.metrics import direction_acc, mae, mape, rmse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="data/processed/btc_features_h1.csv")
    parser.add_argument("--out_dir", default="outputs")
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--test_size", type=int, default=30)
    parser.add_argument("--min_train_size", type=int, default=200)
    parser.add_argument("--ma_win", type=int, default=7)
    args = parser.parse_args()

    data_path = Path(args.data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"데이터셋이 없습니다: {data_path}  →  먼저 build_dataset.py 실행")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds_df = pd.read_csv(data_path, parse_dates=["date"])
    split_cfg = SplitCfg(n_splits=args.n_splits, test_size=args.test_size, min_train_size=args.min_train_size)
    pred_df = backtest_baselines(ds_df, split_cfg=split_cfg, ma_win=args.ma_win)

    metric_rows: list[dict] = []
    for (split_id, model), g in pred_df.groupby(["split_id", "model"], sort=True):
        base_p = g["base_price"].values
        true_y = g["true_y"].values
        pred_y = g["pred_y"].values
        metric_rows.append(
            {
                "scope": "split",
                "split_id": int(split_id),
                "model": str(model),
                "n_obs": int(len(g)),
                "start_date": g["date"].min().date().isoformat(),
                "end_date": g["date"].max().date().isoformat(),
                "mae": mae(true_y, pred_y),
                "rmse": rmse(true_y, pred_y),
                "mape": mape(true_y, pred_y),
                "dir_acc": direction_acc(base_p, true_y, pred_y),
            }
        )

    for model, g in pred_df.groupby("model", sort=True):
        base_p = g["base_price"].values
        true_y = g["true_y"].values
        pred_y = g["pred_y"].values
        metric_rows.append(
            {
                "scope": "all",
                "split_id": -1,
                "model": str(model),
                "n_obs": int(len(g)),
                "start_date": g["date"].min().date().isoformat(),
                "end_date": g["date"].max().date().isoformat(),
                "mae": mae(true_y, pred_y),
                "rmse": rmse(true_y, pred_y),
                "mape": mape(true_y, pred_y),
                "dir_acc": direction_acc(base_p, true_y, pred_y),
            }
        )

    metrics_df = pd.DataFrame(metric_rows).sort_values(["scope", "split_id", "model"]).reset_index(drop=True)
    metrics_path = out_dir / "baseline_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    logger.info("저장: %s", metrics_path)

    last_split = int(pred_df["split_id"].max())
    last_df = pred_df[pred_df["split_id"] == last_split].copy()
    true_s = last_df.groupby("date", sort=True)["true_y"].first()

    plt.figure(figsize=(10, 5))
    plt.plot(true_s.index, true_s.values, label="true", linewidth=2.0)
    for model in sorted(last_df["model"].unique()):
        pred_s = last_df[last_df["model"] == model].set_index("date")["pred_y"].sort_index()
        plt.plot(pred_s.index, pred_s.values, label=model, linewidth=1.5, alpha=0.9)
    plt.title("Baseline Forecast (Last Split)")
    plt.xlabel("Date")
    plt.ylabel("Next-day price (USD)")
    plt.legend()
    plt.tight_layout()
    plot_path = out_dir / "baseline_plot.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()
    logger.info("저장: %s", plot_path)

    print(metrics_df[metrics_df["scope"] == "all"].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
