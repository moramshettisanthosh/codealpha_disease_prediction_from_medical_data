@echo off
title Disease Prediction - Website (port 5173)
cd /d "%~dp0\frontend"

if not exist "node_modules" (
    echo Installing npm packages...
    call npm install
)

echo.
echo Website starting at http://localhost:5173
echo Open that URL in your browser. Keep this window OPEN.
echo.

call npm run dev
pause
