@echo off
chcp 65001 >nul
setlocal EnableExtensions
title AlphaGen Studio 启动器

rem 定位项目根目录（本脚本位于 web\ 下）
set "ROOT=%~dp0.."
cd /d "%ROOT%" 2>nul
if errorlevel 1 (
    echo [错误] 无法进入项目根目录: %ROOT%
    goto :fail
)
set "ROOT=%CD%"

echo ============================================================
echo   AlphaGen Studio 一键启动（Windows）
echo   项目根目录: %ROOT%
echo ============================================================
echo.

rem ---------- 环境探测：缺依赖时给出明确提示，避免窗口一闪而过 ----------
set "PY="
where python >nul 2>&1 && set "PY=python"
if not defined PY (
    where py >nul 2>&1 && set "PY=py"
)
if not defined PY (
    echo [错误] 未找到 Python。请安装 Python 3.9+，安装时勾选 "Add Python to PATH"。
    goto :fail
)
echo [OK] Python 命令: %PY%

%PY% -c "import uvicorn" >nul 2>&1
if errorlevel 1 (
    echo [错误] Python 环境缺少 uvicorn。请先执行:
    echo         %PY% -m pip install -r requirements.txt
    goto :fail
)
echo [OK] uvicorn 已安装

set "PNPM="
where pnpm >nul 2>&1 && set "PNPM=pnpm"
if defined PNPM (
    echo [OK] pnpm 命令: %PNPM%
) else (
    echo [警告] 未找到 pnpm，前端看板将无法启动。
    echo        请先安装 Node.js，再执行: corepack enable  或  npm i -g pnpm
)

rem PYTHONPATH 会被 start 启动的子进程继承
set "PYTHONPATH=%ROOT%"
echo.

echo ==^> [1/2] 启动后端 FastAPI ^(http://localhost:8000^)
echo     将新开一个窗口显示实时日志，请勿关闭。
start "AlphaGen-API" /D "%ROOT%" cmd /k "%PY% -m uvicorn web.api.main:app --host 0.0.0.0 --port 8000"

if defined PNPM (
    echo ==^> [2/2] 启动前端看板 ^(http://localhost:5173^)
    echo     将新开一个窗口显示实时日志，请勿关闭。
    start "AlphaGen-Frontend" /D "%ROOT%\web\frontend" cmd /k "%PNPM% run dev"
) else (
    echo ==^> [2/2] 跳过前端（pnpm 未安装）
)

echo.
echo ============================================================
echo  启动完成，请访问: http://localhost:5173
echo  后端 API 文档: http://localhost:8000/docs
echo.
echo  停止服务: 直接关闭上面两个新开的窗口即可。
echo ============================================================
echo.
echo 按任意键关闭本窗口（不影响已启动的服务）...
pause >nul
endlocal
exit /b 0

:fail
echo.
echo 启动失败，请按上面的提示处理后再试。
pause
endlocal
exit /b 1
