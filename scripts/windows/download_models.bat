@echo off
chcp 65001 >nul
cd /d "%~dp0..\.."
python "src\download_models.py" %*
if "%~1"=="" pause
