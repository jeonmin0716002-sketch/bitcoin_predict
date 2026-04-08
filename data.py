import requests

url = 'https://api.coingecko.com/api/v3/ping'
resp = requests.get(url, timeout=10)

print(resp.status_code)
print(resp.json())

url = 'https://api.coingecko.com/api/v3/coins/bitcoin/market_chart'
params = {
    'vs_currency': 'usd',
    'days': '30',
    'interval': 'daily',
 }
resp = requests.get(url, params=params, timeout=30)
raw_json = resp.json()
print(raw_json.keys())

price_rows = raw_json['prices']
print(len(price_rows))
print(price_rows[:2])

import pandas as pd
price_df = pd.DataFrame(price_rows, columns=['ts_ms', 'price'])
print(price_df.head())

price_df['date'] = pd.to_datetime(price_df['ts_ms'], unit='ms', utc=True)
price_df['date'] = price_df['date'].dt.tz_convert(None).dt.normalize()
price_df = price_df.sort_values('date')
price_df = price_df.groupby('date', as_index=False)['price'].last()

price_df.to_csv('data/raw/btc_sample.csv', index=False)

reload_df = pd.read_csv('data/raw/btc_sample.csv', parse_dates=['date'])
print(reload_df.tail(3))
