@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found at ".venv\Scripts\python.exe".
    echo Please create it first: uv venv .venv --python 3.12 ^&^& uv pip install --python .venv\Scripts\python.exe -r requirements.txt
    pause
    exit /b 1
)

echo Launching Trust XAI Ovary 2.0 Streamlit Application...
".venv\Scripts\python.exe" -m streamlit run application/app.py
if errorlevel 1 (
    echo.
    echo [ERROR] Application exited with an error.
    pause
)
endlocal
