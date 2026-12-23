@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "PYCMD="
where python >nul 2>nul && set "PYCMD=python"
if "%PYCMD%"=="" (
    where py >nul 2>nul && set "PYCMD=py -3"
)

if not "%PYCMD%"=="" (
    if not exist "%~dp0配置\复习选项.json" (
        echo [首次启动] 正在运行 AI 初始化向导（可在 Antigravity 与 Codex 之间二选一）...
        %PYCMD% "%~dp0src\setup_ai.py"
    )
    echo [启动] 正在使用 Python 启动完整跨平台版知识库（支持 Antigravity / Codex 二选一）...
    %PYCMD% "%~dp0src\launch.py" %*
    if errorlevel 1 pause
    exit /b %errorlevel%
)

if exist "%~dp0启动知识库.exe" (
    echo [提示] 未检测到 Python 3，正在回退启动内置 EXE 版本（如需 Codex CLI 支持，请安装 Python 3 并运行本脚本，或运行 重新打包EXE.bat）。
    start "" "%~dp0启动知识库.exe"
    exit /b 0
)

echo [错误] 未找到 Python 3 或 启动知识库.exe，请先安装 Python 3。
pause
endlocal
