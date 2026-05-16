@echo off
title Disease Prediction - Backend (port 8000)
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo Creating virtual environment...
    python -m venv venv
    call venv\Scripts\pip install -r requirements.txt
)

if not exist "models\heart_model.joblib" (
    echo Training models - first run only, please wait...
    venv\Scripts\python.exe backend\run_train.py
)

echo.
echo Backend starting at http://127.0.0.1:8000
echo API docs: http://127.0.0.1:8000/docs
echo Keep this window OPEN. Press Ctrl+C to stop.
echo.

venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
pause
