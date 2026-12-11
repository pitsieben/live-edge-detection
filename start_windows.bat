@echo off
REM Double-click to start Slab Scanner. First run installs everything (10-15 min).
REM Packages are re-checked automatically whenever requirements.txt changes (e.g. after an update).
cd /d "%~dp0"
where python >nul 2>nul || (echo Python not found. Install Python 3.11 from python.org and tick "Add python.exe to PATH". & pause & exit /b 1)
if not exist .venv (
  echo First start: setting things up, this takes a while...
  python -m venv .venv || (pause & exit /b 1)
  .venv\Scripts\python -m pip install --upgrade pip
)
fc /b requirements.txt .venv\requirements.installed >nul 2>nul || (
  echo Installing / updating packages...
  .venv\Scripts\python -m pip install -r requirements.txt || (echo Install failed, see messages above. & pause & exit /b 1)
  copy /y requirements.txt .venv\requirements.installed >nul
)
echo Starting Slab Scanner... your browser will open. Keep this window open while you work.
.venv\Scripts\python -m streamlit run app.py
pause
