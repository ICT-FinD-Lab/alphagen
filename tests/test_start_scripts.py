"""
一键启动脚本契约测试。

web/start.sh（Linux/macOS）与 web/start.bat（Windows）必须保持等价：
同一后端入口、同一前端命令、同一端口，各自平台用各自的后台/前台方式。
避免日后只改一边，导致某一平台用户拿到过时脚本。

Windows 双击场景特别守护：必须做环境探测、失败明确提示、子窗口保持打开、
结尾暂停，否则窗口一闪而过，用户会误以为"没启动"。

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
