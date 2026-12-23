@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0..\.."
set "PY_CMD="
if exist ".venv\Scripts\python.exe" set "PY_CMD=.venv\Scripts\python.exe"
if defined PY_CMD goto :have_py
py -3 -c "import sys" >nul 2>nul
if not errorlevel 1 set "PY_CMD=py -3"
if defined PY_CMD goto :have_py
python -c "import sys; assert sys.version_info[0]>=3" >nul 2>nul
if not errorlevel 1 set "PY_CMD=python"
if defined PY_CMD goto :have_py
python3 -c "import sys; assert sys.version_info[0]>=3" >nul 2>nul
if not errorlevel 1 set "PY_CMD=python3"
if defined PY_CMD goto :have_py
py -c "import sys; assert sys.version_info[0]>=3" >nul 2>nul
if not errorlevel 1 set "PY_CMD=py"
:have_py
if not defined PY_CMD (
    echo [提示] 未检测到 Python 3，请先安装 Python 3.9+（勾选 Add to PATH）后重试。
    pause
    exit /b 1
)
%PY_CMD% "run.py" %*
if errorlevel 1 (
    echo.
    echo [提示] 程序异常退出，请查看上方报错信息。
    pause
)
endlocal
