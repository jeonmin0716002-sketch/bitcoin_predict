# BTC Price Predict & Auto Trader

CoinGecko 가격 데이터로 BTC 다음날 종가를 예측하고, Binance에서 자동매매하는 프로젝트입니다.

## 구조

```
bitcoin_predict/
├── src/
│   ├── data.py         # CoinGecko API 데이터 수집
│   ├── features.py     # 기술적 지표 피처 계산
│   ├── model.py        # GradientBoosting 모델 학습/추론
│   ├── backtest.py     # 시계열 분할 및 베이스라인 백테스트
│   ├── metrics.py      # MAE, RMSE, MAPE, 방향성 정확도
│   ├── trader.py       # Binance 연동 및 주문 실행
│   └── notify.py       # 텔레그램 알림
├── fetch_data.py        # 가격 데이터 다운로드
├── build_dataset.py     # 피처 데이터셋 생성
├── train.py             # 모델 학습
├── evaluate_baseline.py # 베이스라인 성능 평가
├── trade.py             # 자동매매 실행
├── .env.example         # 환경 변수 예시
└── requirements.txt
```

## 피처

| 피처 | 설명 |
|------|------|
| `ret_log` | 로그 수익률 |
| `sma_7` / `sma_14` | 단순 이동평균 (7일, 14일) |
| `ema_12` / `ema_26` | 지수 이동평균 (12일, 26일) |
| `vol_14` | 14일 변동성 (로그 수익률 표준편차) |
| `rsi_14` | RSI (14일) |
| `macd` / `macd_signal` / `macd_hist` | MACD 지표 |

## 시작하기

### 1. 설치

```bash
pip install -r requirements.txt
```

### 2. 환경 변수 설정

```bash
cp .env.example .env
# .env 파일을 열어 Binance, 텔레그램 키 입력
```

### 3. 학습 파이프라인

```bash
# 데이터 수집
python fetch_data.py --days 365

# 피처 데이터셋 생성
python build_dataset.py --days 365

# 베이스라인 성능 확인
python evaluate_baseline.py

# 모델 학습
python train.py
```

### 4. 자동매매

```bash
# 신호 확인만 (주문 없음)
python trade.py --dry_run

# 테스트넷 실제 주문
python trade.py --execute

# 60분마다 자동 반복
python trade.py --execute --loop 60

# 실거래 (주의!)
python trade.py --execute --no_testnet
```

#### trade.py 옵션

| 옵션 | 기본값 | 설명 |
|------|--------|------|
| `--dry_run` | True | 실제 주문 없이 신호만 출력 |
| `--execute` | - | 실제 주문 실행 |
| `--no_testnet` | - | 실거래 모드 (기본: 테스트넷) |
| `--buy_threshold` | 0.005 | 매수 임계값 (예측가 상승 비율) |
| `--sell_threshold` | 0.005 | 매도 임계값 (예측가 하락 비율) |
| `--order_size` | 0.2 | 잔고 대비 주문 비율 |
| `--loop` | 0 | 반복 간격(분), 0이면 1회만 실행 |

## 매매 로직

```
예측가 > 현재가 × 1.005  →  BUY  (잔고의 20% 매수)
예측가 < 현재가 × 0.995  →  SELL (보유량의 20% 매도)
그 외                     →  HOLD
```

## 텔레그램 알림 설정

매매가 실행될 때마다 텔레그램으로 알림이 옵니다.

1. 텔레그램에서 `@BotFather` → `/newbot` → 토큰 발급
2. 봇에게 아무 메세지 전송
3. 아래 URL에서 채팅 ID 확인:
   ```
   https://api.telegram.org/bot<TOKEN>/getUpdates
   ```
4. `.env`에 추가:
   ```
   TELEGRAM_BOT_TOKEN=...
   TELEGRAM_CHAT_ID=...
   ```

> 텔레그램 설정이 없으면 알림만 스킵되고 나머지는 정상 작동합니다.

## 환경 변수 (.env)

```env
BINANCE_API_KEY=your_api_key
BINANCE_API_SECRET=your_api_secret
BINANCE_TESTNET=true          # false로 바꾸면 실거래

TELEGRAM_BOT_TOKEN=your_bot_token
TELEGRAM_CHAT_ID=your_chat_id
```

> Binance 테스트넷 키: https://testnet.binance.vision/

## 주의사항

- 실거래 전 반드시 **테스트넷**으로 충분히 검증하세요.
- 이 모델은 일봉 기준 단기 예측이며, 투자 손실에 대한 책임은 사용자 본인에게 있습니다.
- `.env` 파일은 절대 git에 올리지 마세요 (`.gitignore`에 포함되어 있습니다).
