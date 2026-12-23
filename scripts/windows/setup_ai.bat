@echo off
chcp 65001 >nul
cd /d "%~dp0..\.."
python "src\setup_ai.py" %*
if "%~1"=="" pause
