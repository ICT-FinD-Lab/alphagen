@echo off
chcp 65001 >nul
setlocal EnableExtensions

rem ============================================================
rem  AlphaGen Studio 一键启动脚本（Windows / 前后端分离）
rem  用法: 双击本文件，或在项目根目录执行  web\start.bat
rem  与 web/start.sh 等价：后端 http://localhost:8000
rem                        前端 http://localhost:5173
rem ============================================================

rem 定位项目根目录（本脚本位于 web\ 下）
set "ROOT=%~dp0.."
cd /d "%ROOT%" 2>nul
if errorlevel 1 (
    echo [错误] 无法进入项目根目录: %ROOT%
    endlocal & exit /b 1
)
set "ROOT=%CD%"

rem 日志目录（对应 start.sh 的 /tmp，Windows 落在项目 logs\）
if not exist "%ROOT%\logs" mkdir "%ROOT%\logs"

rem PYTHONPATH 会被 start 启动的子进程继承
set "PYTHONPATH=%ROOT%"

echo ==^> [1/2] 启动 FastAPI 后端 (http://localhost:8000)
start "AlphaGen-API" /D "%ROOT%" cmd /c "python -m uvicorn web.api.main:app --host 0.0.0.0 --port 8000 > logs\agen_api.log 2>&1"
echo     后端日志: %ROOT%\logs\agen_api.log

echo ==^> [2/2] 启动前端看板 (http://localhost:5173)
start "AlphaGen-Frontend" /D "%ROOT%\web\frontend" cmd /c "pnpm run dev > ..\..\logs\agen_fe.log 2>&1"
echo     前端日志: %ROOT%\logs\agen_fe.log

echo.
echo 启动完成，请访问: http://localhost:5173
echo 后端 API 文档: http://localhost:8000/docs
echo.
echo 停止服务: 关闭标题为 AlphaGen-API 和 AlphaGen-Frontend 的两个窗口；
echo           或执行 taskkill /F /FI "WINDOWTITLE eq AlphaGen-API*"
echo           以及       taskkill /F /FI "WINDOWTITLE eq AlphaGen-Frontend*"
echo.
endlocal
exit /b 0
