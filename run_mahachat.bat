@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
    echo [MahaChat] Creating virtual environment .venv...
    python -m venv .venv
    if errorlevel 1 (
        echo [Error] Failed to create .venv. Make sure Python is installed and on PATH.
        pause
        exit /b 1
    )
    call ".venv\Scripts\activate.bat"
    echo [MahaChat] Installing dependencies from requirements.txt...
    pip install -r requirements.txt
) else (
    call ".venv\Scripts\activate.bat"
)

echo [MahaChat] Starting Streamlit app...
streamlit run app.py
if errorlevel 1 (
    echo [Error] Streamlit exited with an error.
    pause
)
