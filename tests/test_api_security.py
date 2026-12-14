"""
白金迭代第 7 轮：Web API 输入安全加固。

守护三个真实缺口：
  1) data_generate 路径遍历（filename=../../evil → 不得写到 DATA_DIR 之外）
  2) n_days 无上限（10**9 → 不得 OOM，应由 pydantic 422 拒绝）
  3) 上传无大小限制（分块读取超 50MB → 413 拒绝且不落盘）
"""
from __future__ import annotations

from fastapi.testclient import TestClient

from web.api import main as main_mod
from web.api.main import app

client = TestClient(app)


def test_generate_filename_path_traversal_sanitized(tmp_path, monkeypatch):
    """filename 含 ../ 时只取纯文件名，产物必须落在 DATA_DIR 内。"""
    monkeypatch.setattr(main_mod, "DATA_DIR", tmp_path)
    payload = {
        "filename": "../../../tmp/evil_generated.csv",
        "n_days": 200, "fmt": "csv",
    }
    r = client.post("/api/data/generate", json=payload)
    assert r.status_code == 200
    d = r.json()
    # 文件名被净化为纯名字，不含路径分隔符
    assert "/" not in d["name"] and ".." not in d["name"]
    assert d["name"] == "evil_generated.csv"
    # 产物确实在隔离目录内；仓库外无残留
    assert (tmp_path / "evil_generated.csv").exists()


def test_generate_absolute_path_sanitized(tmp_path, monkeypatch):
    monkeypatch.setattr(main_mod, "DATA_DIR", tmp_path)
    r = client.post("/api/data/generate", json={
        "filename": "/etc/cron.d/pwned.csv", "n_days": 200,
    })
    assert r.status_code == 200
    assert r.json()["name"] == "pwned.csv"
    assert (tmp_path / "pwned.csv").exists()


def test_generate_rejects_huge_n_days():
    """n_days 超限应被 pydantic 422 拒绝，避免分配超大数组 OOM。"""
    r = client.post("/api/data/generate", json={
        "filename": "huge.csv", "n_days": 10 ** 9,
    })
    assert r.status_code == 422


def test_generate_rejects_too_few_days():
    r = client.post("/api/data/generate", json={
        "filename": "tiny.csv", "n_days": 5,
    })
    assert r.status_code == 422


def test_upload_oversized_rejected(tmp_path, monkeypatch):
    """超过上限上传应 413 拒绝，且不残留临时文件。"""
    monkeypatch.setattr(main_mod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(main_mod, "MAX_UPLOAD_BYTES", 1024)  # 临时降到 1KB 便于测试
    big = b"x" * 2048
    r = client.post(
        "/api/data/upload",
        files={"file": ("big.csv", big, "text/csv")},
    )
    assert r.status_code == 413
    assert "上限" in r.json()["detail"]
    # 无残留临时文件
    assert not list(tmp_path.glob("__uploading__*"))
