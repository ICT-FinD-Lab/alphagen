"""
一键启动脚本契约测试。

web/start.sh（Linux/macOS）与 web/start.bat（Windows）必须保持等价：
同一后端入口、同一前端命令、同一端口，各自平台对应各自的日志落点。
避免日后只改一边，导致 Windows 用户拿到过时脚本。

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
    for token in ("web.api.main:app", "8000", "5173", "pnpm run dev"):
        assert token in sh, f"start.sh 缺少 {token}"
        assert token in bat, f"start.bat 缺少 {token}"


def test_platform_specific_contract():
    """各平台用各自后台方式，日志落点符合各自约定。"""
    sh = SH.read_text(encoding="utf-8-sig")
    bat = BAT.read_text(encoding="utf-8-sig")
    # Linux: nohup 后台 + /tmp 日志
    assert "nohup" in sh
    assert "/tmp/agen_api.log" in sh
    assert "/tmp/agen_fe.log" in sh
    # Windows: start 新窗口 + logs\ 日志（CRLF 不影响子串匹配）
    assert 'start "AlphaGen-API"' in bat
    assert 'start "AlphaGen-Frontend"' in bat
    assert "logs\\agen_api.log" in bat
    assert "logs\\agen_fe.log" in bat
    assert "PYTHONPATH" in bat
