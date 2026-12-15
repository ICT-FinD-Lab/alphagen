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
rem PYTHONPATH 会被 start 启动的子进程继承
set "PYTHONPATH=%ROOT%"

echo ============================================================
echo   AlphaGen Studio 一键启动（Windows）
echo   自动安装缺失依赖 / 自动释放被占用端口
echo   项目根目录: %ROOT%
echo ============================================================
echo.

rem ---------- 1. Python 运行时 ----------
set "PY="
where python >nul 2>&1 && set "PY=python"
if not defined PY (
    where py >nul 2>&1 && set "PY=py"
)
if not defined PY (
    echo [错误] 未找到 Python。请安装 Python 3.9+ 并勾选 "Add Python to PATH"。
    goto :fail
)
echo [OK] Python 命令: %PY%

rem ---------- 2. Python 依赖：缺则自动安装 ----------
%PY% -c "import uvicorn, fastapi, numpy, pandas, pydantic" >nul 2>&1
if not errorlevel 1 goto :py_deps_ok
echo [自动安装] 缺少 Python 依赖，正在 pip install -r requirements.txt（首次较慢，请耐心）...
%PY% -m pip install -r "%ROOT%\requirements.txt"
if errorlevel 1 (
    echo [错误] Python 依赖安装失败。请手动执行: %PY% -m pip install -r requirements.txt
    goto :fail
)
echo [OK] Python 依赖安装完成
:py_deps_ok
echo [OK] Python 依赖齐全

rem ---------- 3. Node / pnpm：缺则自动安装 ----------
set "PNPM="
where node >nul 2>&1
if errorlevel 1 goto :no_node
echo [OK] Node.js 已就绪
where pnpm >nul 2>&1
if not errorlevel 1 set "PNPM=pnpm"
if defined PNPM goto :have_pnpm
echo [自动安装] 未找到 pnpm，尝试 corepack / npm 安装...
where corepack >nul 2>&1
if errorlevel 1 goto :install_pnpm
corepack enable >nul 2>&1
corepack prepare pnpm@latest --activate >nul 2>&1
where pnpm >nul 2>&1
if not errorlevel 1 set "PNPM=pnpm"
if defined PNPM goto :have_pnpm
:install_pnpm
npm i -g pnpm
where pnpm >nul 2>&1
if not errorlevel 1 set "PNPM=pnpm"
:have_pnpm
if not defined PNPM goto :no_pnpm
echo [OK] pnpm 命令: %PNPM%
if exist "%ROOT%\web\frontend\node_modules" goto :deps_ok
echo [自动安装] 前端依赖未安装，正在 pnpm install（首次较慢）...
pushd "%ROOT%\web\frontend"
call pnpm install
popd
echo [OK] pnpm install 结束
:deps_ok
goto :after_node
:no_node
echo [警告] 未找到 Node.js，前端看板无法自动安装。请先安装 Node.js 20+。
goto :after_node
:no_pnpm
echo [警告] pnpm 安装失败，前端看板将跳过。请手动执行: npm i -g pnpm
:after_node

rem ---------- 4. 端口清理：占用则自动杀掉 ----------
echo.
echo [清理] 检查并释放端口 8000 / 5173 ...
call :freeport 8000
call :freeport 5173
echo.

rem ---------- 5. 启动 ----------
echo ==^> [1/2] 启动后端 FastAPI ^(http://localhost:8000^)
echo     新窗口显示实时日志，请勿关闭。
start "AlphaGen-API" /D "%ROOT%" cmd /k "%PY% -m uvicorn web.api.main:app --host 0.0.0.0 --port 8000"

if not defined PNPM goto :no_fe
echo ==^> [2/2] 启动前端看板 ^(http://localhost:5173^)
echo     新窗口显示实时日志，请勿关闭。
start "AlphaGen-Frontend" /D "%ROOT%\web\frontend" cmd /k "pnpm run dev"
goto :launched
:no_fe
echo ==^> [2/2] 跳过前端（Node.js/pnpm 不可用）
:launched

echo.
echo ============================================================
echo  启动完成，请访问: http://localhost:5173
echo  后端 API 文档: http://localhost:8000/docs
echo  停止服务: 关闭上面两个新窗口即可。
echo ============================================================
echo.
echo 按任意键关闭本窗口（不影响已启动的服务）...
pause >nul
endlocal
exit /b 0

rem 释放指定端口上 LISTENING 的进程
:freeport
set "PORT=%~1"
set "KILLED="
for /f "tokens=5" %%P in ('netstat -ano ^| findstr ":%PORT% " ^| findstr "LISTENING"') do (
    taskkill /F /PID %%P >nul 2>&1
    echo     已释放端口 %PORT%：终止 PID %%P
    set "KILLED=1"
)
if defined KILLED (
    echo     端口 %PORT% 已清理
) else (
    echo     端口 %PORT% 空闲
)
exit /b 0

:fail
echo.
echo 启动失败，请按上面的提示处理后再试。
pause
endlocal
exit /b 1
