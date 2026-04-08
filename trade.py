"""Binance 자동매매 실행 스크립트.

사용법:
    # 1회 신호 확인 (실제 주문 없음)
    python trade.py --dry_run

    # 1회 실제 주문 실행 (테스트넷)
    python trade.py

    # 실거래 (위험! 신중하게)
    python trade.py --no_testnet

    # N분 간격 반복 실행
    python trade.py --loop 60   # 60분마다
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from src.trader import TradingConfig, run_once

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="BTC 자동매매 (Binance)")
    parser.add_argument(
        "--model_path", default=None, help="모델 파일 경로 (기본: models/btc_gbr.pkl)"
    )
    parser.add_argument(
        "--dry_run", action="store_true", default=True,
        help="실제 주문 없이 신호만 출력 (기본: True)",
    )
    parser.add_argument(
        "--execute", action="store_true",
        help="실제 주문 실행 (--dry_run 무효화)",
    )
    parser.add_argument(
        "--no_testnet", action="store_true",
        help="실거래 모드 (기본: 테스트넷)",
    )
    parser.add_argument(
        "--buy_threshold", type=float, default=0.005,
        help="매수 임계값 (기본: 0.005 = 0.5%%)",
    )
    parser.add_argument(
        "--sell_threshold", type=float, default=0.005,
        help="매도 임계값 (기본: 0.005 = 0.5%%)",
    )
    parser.add_argument(
        "--order_size", type=float, default=0.2,
        help="잔고 대비 주문 비율 (기본: 0.2 = 20%%)",
    )
    parser.add_argument(
        "--loop", type=int, default=0,
        help="반복 간격 (분). 0이면 1회만 실행",
    )
    args = parser.parse_args()

    dry_run = not args.execute
    testnet = not args.no_testnet

    if not testnet and dry_run is False:
        confirm = input("⚠️  실거래 모드입니다. 계속하려면 'yes' 입력: ")
        if confirm.strip().lower() != "yes":
            print("취소되었습니다.")
            return 0

    cfg = TradingConfig(
        buy_threshold=args.buy_threshold,
        sell_threshold=args.sell_threshold,
        order_size_ratio=args.order_size,
        testnet=testnet,
    )
    model_path = Path(args.model_path) if args.model_path else None

    logger.info(
        "설정 — 테스트넷: %s | DRY-RUN: %s | 매수 임계: %.3f%% | 매도 임계: %.3f%% | 주문 비율: %.0f%%",
        cfg.testnet,
        dry_run,
        cfg.buy_threshold * 100,
        cfg.sell_threshold * 100,
        cfg.order_size_ratio * 100,
    )

    if args.loop > 0:
        logger.info("%d분 간격으로 반복 실행합니다. 종료하려면 Ctrl+C", args.loop)
        while True:
            try:
                result = run_once(cfg=cfg, model_path=model_path, dry_run=dry_run)
                logger.info("결과: %s", result)
            except Exception as exc:
                logger.error("실행 오류: %s", exc)
            time.sleep(args.loop * 60)
    else:
        result = run_once(cfg=cfg, model_path=model_path, dry_run=dry_run)
        logger.info("결과: %s", result)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
