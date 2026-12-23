@echo off
chcp 65001 >nul
cd /d "%~dp0"
set GPU_KB_USE_GPU=auto
set GPU_KB_PROC_MODE=auto
set GPU_KB_CALC_TOOL=0
set LLAMA_ARG_CACHE_RAM=0
echo [GPU知识库 · RAG+流程验算增强版] 自动检测独显加速（无独显自动回退CPU）...
python "%~dp0src\rag_server.py" %*
if errorlevel 1 pause
