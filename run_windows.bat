@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if errorlevel 1 (
    echo Python launcher not found. Install Python 3.11 or 3.12 first.
    pause
    exit /b 1
)

if not exist .venv (
    py -3.11 -m venv .venv
    if errorlevel 1 (
        echo Could not create the virtual environment.
        echo Make sure Python 3.11 is installed.
        pause
        exit /b 1
    )
)

call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
pause
