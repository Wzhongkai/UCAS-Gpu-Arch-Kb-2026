@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if %errorlevel%==0 (
    python "%~dp0src\download_models.py" %*
    goto :done
)
where py >nul 2>nul
if %errorlevel%==0 (
    py -3 "%~dp0src\download_models.py" %*
    goto :done
)

echo [提示] 未检测到 Python 3，无法运行下载脚本。请先安装 Python 3 后重试。
:done
if "%~1"=="" pause
endlocal
