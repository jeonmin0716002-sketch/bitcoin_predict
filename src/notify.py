"""텔레그램 알림 모듈.

환경 변수 (또는 .env):
    TELEGRAM_BOT_TOKEN  - @BotFather 에서 발급받은 토큰
    TELEGRAM_CHAT_ID    - 메세지 받을 채팅방 ID

채팅 ID 확인 방법:
    1. 봇에게 아무 메세지나 보내기
    2. 브라우저에서 열기:
       https://api.telegram.org/bot<YOUR_TOKEN>/getUpdates
    3. result[0].message.chat.id 값 복사
"""

from __future__ import annotations

import logging
import os

import requests
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

_BASE_URL = "https://api.telegram.org/bot{token}/sendMessage"

_SIGNAL_EMOJI = {"BUY": "🟢", "SELL": "🔴", "HOLD": "⚪"}


def send_message(text: str) -> bool:
    """텔레그램으로 메세지를 보낸다. 설정이 없으면 조용히 스킵."""
    token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "")

    if not token or not chat_id:
        logger.debug("텔레그램 미설정 — 알림 스킵")
        return False

    try:
        resp = requests.post(
            _BASE_URL.format(token=token),
            json={"chat_id": chat_id, "text": text, "parse_mode": "HTML"},
            timeout=10,
        )
        resp.raise_for_status()
        logger.info("텔레그램 알림 전송 완료")
        return True
    except Exception as exc:
        logger.error("텔레그램 전송 실패: %s", exc)
        return False


def notify_trade(
    signal: str,
    current_price: float,
    predicted_price: float,
    order: dict | None,
    testnet: bool,
    dry_run: bool,
) -> None:
    """매매 신호/주문 결과를 텔레그램으로 알린다."""
    emoji = _SIGNAL_EMOJI.get(signal, "❓")
    change_pct = (predicted_price - current_price) / current_price * 100
    tags = ("".join([
        "[테스트넷] " if testnet else "",
        "[DRY-RUN] " if dry_run else "",
    ]))

    lines = [
        f"<b>{tags}BTC 자동매매 알림</b>",
        f"신호: {emoji} <b>{signal}</b>",
        f"현재가: <b>${current_price:,.2f}</b>",
        f"예측가: <b>${predicted_price:,.2f}</b> ({change_pct:+.2f}%)",
    ]

    if order:
        lines += [
            "─────────────────",
            f"주문 ID: {order.get('orderId', '-')}",
            f"상태: {order.get('status', '-')}",
            f"수량: {order.get('executedQty', '-')} BTC",
        ]
    elif signal != "HOLD":
        lines.append("주문: 잔고 부족으로 스킵")

    send_message("\n".join(lines))


def notify_error(exc: Exception, testnet: bool) -> None:
    """오류 발생 시 텔레그램으로 알린다."""
    tag = "[테스트넷] " if testnet else ""
    send_message(
        f"<b>{tag}⚠️ 자동매매 오류</b>\n"
        f"<code>{type(exc).__name__}: {exc}</code>"
    )
