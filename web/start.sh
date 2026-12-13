#!/usr/bin/env bash
# AlphaGen Studio 一键启动脚本（前后端分离）
# 用法: bash web/start.sh
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "==> [1/2] 启动 FastAPI 后端 (http://localhost:8000)"
PYTHONPATH="$ROOT" nohup uvicorn web.api.main:app --host 0.0.0.0 --port 8000 > /tmp/agen_api.log 2>&1 &
echo "    后端日志: /tmp/agen_api.log"

echo "==> [2/2] 启动前端看板 (http://localhost:5173)"
cd "$ROOT/web/frontend"
nohup pnpm run dev > /tmp/agen_fe.log 2>&1 &
echo "    前端日志: /tmp/agen_fe.log"

echo ""
echo "启动完成，请访问: http://localhost:5173"
echo "后端 API 文档: http://localhost:8000/docs"
echo ""
echo "停止服务: pkill -f 'uvicorn web.api.main' ; pkill -f 'vite'"
