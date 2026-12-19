@echo off
cd /d %~dp0
call .venv\Scripts\activate.bat
python main.py dashboard --out reports\dashboard.html
start "" reports\dashboard.html
pause
