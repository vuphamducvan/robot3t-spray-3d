@echo off
title Robot3T Web Control Server + Unity UDP Bridge
cd /d "%~dp0"
echo ============================================================
echo   ROBOT3T WEB STUDIO (HTTP :8080 + UNITY UDP :9090 / :9091)
echo ============================================================
".\.venv_garment\Scripts\python.exe" "web_server\robot3t_server.py" --open-browser
pause
