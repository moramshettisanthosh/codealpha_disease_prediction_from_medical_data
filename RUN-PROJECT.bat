@echo off
cd /d "%~dp0"
echo Starting backend and frontend in two windows...
start "Backend - Disease Prediction" cmd /k "%~dp0start-backend.bat"
timeout /t 3 /nobreak >nul
start "Website - Disease Prediction" cmd /k "%~dp0start-frontend.bat"
echo.
echo Two windows should open. Wait for:
echo   Backend:  Uvicorn running on http://127.0.0.1:8000
echo   Website:  Local: http://localhost:5173/
echo.
echo Then open in browser: http://localhost:5173
echo.
pause
