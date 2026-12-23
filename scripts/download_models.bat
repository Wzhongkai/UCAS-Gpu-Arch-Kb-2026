@echo off
chcp 65001 >nul
cd /d "%~dp0.."
python "%~dp0..\src\download_models.py" %*
if "%~1"=="" pause
