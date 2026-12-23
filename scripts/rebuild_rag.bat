@echo off
chcp 65001 >nul
cd /d "%~dp0.."
python "%~dp0..\src\build_rag.py" %*
pause
