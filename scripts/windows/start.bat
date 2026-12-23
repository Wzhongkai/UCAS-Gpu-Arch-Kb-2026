@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0..\.."
set "GPU_KB_USE_GPU=auto"
set "GPU_KB_PROC_MODE=auto"
set "GPU_KB_MULTI_AUDIT=1"
set "LLAMA_ARG_CACHE_RAM=0"
if /I "%~1"=="--cpu" (set "GPU_KB_USE_GPU=0" & shift)
if /I "%~1"=="--no-audit" (set "GPU_KB_MULTI_AUDIT=0" & shift)
where python >nul 2>nul && (python "src\rag_server.py" %1 %2 %3 %4 & goto :done)
where py >nul 2>nul && (py -3 "src\rag_server.py" %1 %2 %3 %4 & goto :done)
echo [提示] 未检测到 Python 3，请先运行 scripts\windows\setup.bat 完成环境配置。
pause
:done
endlocal
