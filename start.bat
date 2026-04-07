@echo off
title Sign Language Detection — Launcher
color 0A

echo.
echo  =====================================================
echo   Sign Language Detection ^| Server + Client Launcher
echo  =====================================================
echo.

echo [1/2] Starting inference server on http://localhost:8000 ...
start "SignSense Server" cmd /k "cd /d %~dp0 && python server.py"

timeout /t 4 >nul

echo [2/2] Opening browser dashboard ...
start "" "http://localhost:8000"

timeout /t 2 >nul

echo [3/3] Starting webcam capture client ...
python client.py

pause
