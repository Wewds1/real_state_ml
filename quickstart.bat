@echo off
REM Quick start script for the Real Estate ML project (Windows)

setlocal enabledelayedexpansion

echo.
echo ==========================================
echo Real Estate ML - Quick Start (Windows)
echo ==========================================
echo.

REM Check Python
echo Checking Python installation...
python --version || (
    echo ERROR: Python not found. Please install Python 3.10+
    pause
    exit /b 1
)

REM Setup venv
echo Setting up virtual environment...
if not exist "venv" (
    python -m venv venv
)

call venv\Scripts\activate.bat

REM Install dependencies
echo Installing dependencies...
pip install -q -r requirements.txt

REM Process data
echo Processing data...
python scripts\process_data.py

REM Train model
echo Training model...
python scripts\train_model.py

REM Run tests
echo Running tests...
python -m pytest tests/ -q

REM Success message
echo.
echo ==========================================
echo Setup Complete!
echo ==========================================
echo.
echo To start the API server, run:
echo   python -m uvicorn src.api:app --host 0.0.0.0 --port 7000
echo.
echo Then open in browser:
echo   http://localhost:7000/
echo.
echo API documentation:
echo   http://localhost:7000/docs
echo.
pause
