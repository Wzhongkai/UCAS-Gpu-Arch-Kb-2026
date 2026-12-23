@echo off
chcp 65001 >nul
cd /d "%~dp0"
set GPU_KB_USE_GPU=auto
set GPU_KB_PROC_MODE=shadow
set GPU_KB_CALC_TOOL=0
set LLAMA_ARG_CACHE_RAM=0
python "%~dp0src\rag_server.py" %*
if errorlevel 1 pause
