@echo off
title PaiGen AI - Autonomous Home Security Sentinel
echo ==========================================================
echo   PaiGen AI: Autonomous Home Security Sentinel (J.A.R.V.I.S.)
echo   Architect: Arjun Singh
echo   Perception: Optical (Webcam 0) + Bluetooth (CH / vivo V29)
echo ==========================================================
echo.

cd /d "%~dp0"

set "PY_EXE=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if not exist "%PY_EXE%" (
    where python >nul 2>nul
    if %errorlevel% equ 0 (
        set "PY_EXE=python"
    ) else (
        echo [ERROR] Python 3.11 not found!
        pause
        exit /b 1
    )
)

echo Starting PaiGen Home Security Sentinel...
"%PY_EXE%" -m paigen.security.home_sentinel
pause
