@echo off
chcp 65001 >nul
cd /d "%~dp0..\.."
python "src\build_rag.py" %*
pause
