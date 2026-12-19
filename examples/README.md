# Examples

`generate_synthetic_sample.py` creates `synthetic_sample_m1.csv` — clearly
labelled **synthetic** data for a smoke test only. It is not market data;
results on it say nothing about profitability. For real research, download
real XAUUSD history from your MT5 demo terminal (`main.py download-history`)
or export candles/ticks to CSV and use `main.py validate-data` first.
