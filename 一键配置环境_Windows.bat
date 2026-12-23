@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if %errorlevel%==0 (
    python "%~dp0setup_env.py" %*
    goto :done
)
where py >nul 2>nul
if %errorlevel%==0 (
    py -3 "%~dp0setup_env.py" %*
    goto :done
)

echo [提示] 未检测到 Python 3，请先从 https://www.python.org/downloads/ 安装 Python 3.9+ 并勾选 Add to PATH。
:done
if "%~1"=="" pause
endlocal
