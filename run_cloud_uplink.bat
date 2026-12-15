@echo off
title PaiGen AI - Render Parent Bridge & PC Uplink
echo ====================================================================
echo   PaiGen AI: Render Parent Bridge ^& PC Workstation Uplink
echo   Connects your Windows PC ^<--^> Render (https://paigen-ai-cloud.onrender.com)
echo   Control your PC and PaiGen Brain from both PC and Vivo V29 APK.
echo ====================================================================
echo.

cd /d "%~dp0"
if not defined PAIGEN_MIND_MODE set "PAIGEN_MIND_MODE=ollama"
if not defined PAIGEN_DISABLE_GEMINI set "PAIGEN_DISABLE_GEMINI=1"
python -m paigen.server.cloud_uplink
pause
