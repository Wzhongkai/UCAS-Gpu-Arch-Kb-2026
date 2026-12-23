@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if %errorlevel%==0 (
    python "%~dp0src\setup_ai.py" %*
    goto :done
)
where py >nul 2>nul
if %errorlevel%==0 (
    py -3 "%~dp0src\setup_ai.py" %*
    goto :done
)

echo [提示] 未检测到 Python 3，无法运行命令行交互脚本。
echo 你可以安装 Python 3，或直接启动知识库并在右上角「设置」页面配置。
:done
if "%~1"=="" pause
endlocal
