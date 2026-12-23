@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
where python >nul 2>nul && (python "%~dp0scripts\setup_env.py" %* & goto :done)
where py >nul 2>nul && (py -3 "%~dp0scripts\setup_env.py" %* & goto :done)
echo [提示] 未检测到 Python 3，请先安装 Python 3.9+ 并勾选 Add to PATH。
:done
if "%~1"=="" pause
endlocal
