@echo off
REM Double-click to start Slab Scanner (Windows).
REM Uses conda (env "slabscan") if Anaconda/Miniconda is installed, otherwise a local .venv folder.
REM The first run installs everything (10-15 min); later runs start in seconds.
cd /d "%~dp0"
set ENV=slabscan
set CONDA=
for %%c in ("%USERPROFILE%\miniconda3" "%USERPROFILE%\anaconda3" "%USERPROFILE%\miniforge3" "%LOCALAPPDATA%\miniconda3" "%ProgramData%\miniconda3" "%ProgramData%\anaconda3") do (
  if not defined CONDA if exist "%%~c\condabin\conda.bat" set "CONDA=%%~c\condabin\conda.bat"
)
if not defined CONDA (where conda >nul 2>nul && set CONDA=conda)

if defined CONDA (
  echo Using conda environment "%ENV%"
  call "%CONDA%" env list | findstr /b /c:"%ENV% " >nul || (
    echo First start: creating the environment, this takes a while...
    call "%CONDA%" env create -f environment.yml || (echo Setup failed, see messages above. & pause & exit /b 1)
  )
  echo Starting Slab Scanner... your browser will open. Keep this window open while you work.
  call "%CONDA%" run --no-capture-output -n %ENV% python -m streamlit run app.py
  pause
  exit /b
)

where python >nul 2>nul || (echo Python not found. Install Python 3.11 from python.org and tick "Add python.exe to PATH". & pause & exit /b 1)
if not exist .venv (
  echo First start: setting things up, this takes a while...
  python -m venv .venv || (pause & exit /b 1)
  .venv\Scripts\python -m pip install --upgrade pip
  .venv\Scripts\python -m pip install -r requirements.txt || (echo Setup failed, see messages above. & rmdir /s /q .venv & pause & exit /b 1)
)
echo Starting Slab Scanner... your browser will open. Keep this window open while you work.
.venv\Scripts\python -m streamlit run app.py
pause
