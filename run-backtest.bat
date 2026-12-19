@echo off
cd /d %~dp0
call .venv\Scripts\activate.bat
python examples\generate_synthetic_sample.py
python main.py backtest --input examples\synthetic_sample_m1.csv --strategy breakout --out reports\synthetic-smoke
echo.
echo Report: reports\synthetic-smoke\report.html  (SYNTHETIC smoke test only, not market results)
pause
