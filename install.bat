@echo off
setlocal
cd /d %~dp0
py -3.12 --version >nul 2>nul
if %errorlevel%==0 (
  set PYCMD=py -3.12
  goto :found
)
py -3.11 --version >nul 2>nul
if %errorlevel%==0 (
  set PYCMD=py -3.11
  goto :found
)
echo.
echo Python 3.12 or 3.11 was not found.
echo Please install Python 3.12 64-bit from python.org, tick "Add python.exe to PATH",
echo then run install.bat again. Newer Python versions can crash pandas on Windows.
pause
exit /b 1
:found
echo Using %PYCMD%
if exist .venv rmdir /s /q .venv
%PYCMD% -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt pytest
echo.
echo Install finished. Next: run-tests.bat
pause
