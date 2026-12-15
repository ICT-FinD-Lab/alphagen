"""
一键启动脚本契约测试。

web/start.sh（Linux/macOS）与 web/start.bat（Windows）必须保持等价：
同一后端入口、同一前端命令、同一端口，各自平台用各自的后台/前台方式。
避免日后只改一边，导致某一平台用户拿到过时脚本。

Windows 双击场景特别守护：
  1. 环境探测、失败明确提示、子窗口保持打开、结尾暂停（防一闪而过）；
  2. 缺失依赖自动安装（Python 包 / pnpm / 前端 node_modules）；
  3. 端口占用自动杀掉（netstat 定位 PID + taskkill 释放）。

本测试不依赖 Windows 环境，只做文本契约校验，Linux 上同样运行。
"""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SH = REPO_ROOT / "web" / "start.sh"
BAT = REPO_ROOT / "web" / "start.bat"


def test_both_scripts_exist():
    assert SH.is_file(), f"缺少 {SH}"
    assert BAT.is_file(), f"缺少 {BAT}"


def test_common_contract():
    """双平台共有的后端入口、前端命令与端口必须一致。"""
    sh = SH.read_text(encoding="utf-8-sig")
    bat = BAT.read_text(encoding="utf-8-sig")
    for token in ("web.api.main:app", "8000", "5173", "run dev"):
        assert token in sh, f"start.sh 缺少 {token}"
        assert token in bat, f"start.bat 缺少 {token}"


def test_platform_specific_contract():
    """各平台用各自方式运行，Windows 侧必须防『一闪而过』。"""
    sh = SH.read_text(encoding="utf-8-sig")
    bat = BAT.read_text(encoding="utf-8-sig")
    # Linux: nohup 后台 + /tmp 日志
    assert "nohup" in sh
    assert "/tmp/agen_api.log" in sh
    assert "/tmp/agen_fe.log" in sh
    # Windows: start 新窗口 + PYTHONPATH
    assert 'start "AlphaGen-API"' in bat
    assert 'start "AlphaGen-Frontend"' in bat
    assert "PYTHONPATH" in bat
    # 双击不闪退：环境探测 + 明确失败提示 + 子窗口保持 + 结尾暂停
    assert "where python" in bat
    assert "where pnpm" in bat
    assert "cmd /k" in bat
    assert ":fail" in bat
    assert "pause" in bat


def test_auto_install_contract():
    """缺失依赖必须自动安装：Python 包、pnpm、前端 node_modules。"""
    bat = BAT.read_text(encoding="utf-8-sig")
    # Python 依赖：探测 import 失败则 pip install -r requirements.txt
    assert "import uvicorn, fastapi, numpy, pandas, pydantic" in bat
    assert "pip install -r" in bat
    assert "requirements.txt" in bat
    # pnpm：corepack / npm 兜底安装
    assert "corepack enable" in bat
    assert "npm i -g pnpm" in bat
    # 前端依赖：node_modules 缺失则 pnpm install
    assert "node_modules" in bat
    assert "pnpm install" in bat


def test_port_cleanup_contract():
    """端口占用必须自动杀掉：netstat 定位 PID + taskkill 释放。"""
    bat = BAT.read_text(encoding="utf-8-sig")
    assert "netstat -ano" in bat
    assert "LISTENING" in bat
    assert "taskkill /F /PID" in bat
    assert "call :freeport 8000" in bat
    assert "call :freeport 5173" in bat
