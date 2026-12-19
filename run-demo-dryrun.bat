@echo off
cd /d %~dp0
call .venv\Scripts\activate.bat
python examples\generate_synthetic_sample.py
python main.py demo --input examples\synthetic_sample_m1.csv --max-iterations 300
echo.
echo Paper dry-run finished. No real or demo order was placed.
pause
