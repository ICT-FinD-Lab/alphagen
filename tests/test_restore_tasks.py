"""
白金迭代第 5 轮：服务重启后的僵尸任务恢复。

原逻辑：_restore_tasks 原样加载历史任务，服务在训练中重启后状态卡在 running，
pid 已失效无法 stop，前端永远轮询。修复：加载时把 running/queued 标记为 interrupted。
"""
from __future__ import annotations

import json

import pytest

from web.api import main as main_mod


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(main_mod, "TASKS_DIR", tmp_path)
    monkeypatch.setattr(main_mod, "TASKS", {})
    return tmp_path


def test_restore_marks_running_as_interrupted(isolated):
    (isolated / "a.json").write_text(json.dumps({
        "id": "a", "status": "running", "pid": 12345,
        "created_at": "2020-01-01T00:00:00",
    }))
    main_mod._restore_tasks()
    t = main_mod.TASKS["a"]
    assert t["status"] == "interrupted"
    assert "重启" in t["error"]
    assert t["finished_at"]


def test_restore_marks_queued_as_interrupted(isolated):
    (isolated / "b.json").write_text(json.dumps({"id": "b", "status": "queued"}))
    main_mod._restore_tasks()
    assert main_mod.TASKS["b"]["status"] == "interrupted"


def test_restore_keeps_terminal_statuses(isolated):
    (isolated / "done.json").write_text(json.dumps({"id": "d", "status": "done", "best_ic": 0.2}))
    (isolated / "fail.json").write_text(json.dumps({"id": "f", "status": "failed", "error": "x"}))
    (isolated / "stop.json").write_text(json.dumps({"id": "s", "status": "stopped"}))
    main_mod._restore_tasks()
    assert main_mod.TASKS["d"]["status"] == "done"
    assert main_mod.TASKS["d"]["best_ic"] == 0.2
    assert main_mod.TASKS["f"]["status"] == "failed"
    assert main_mod.TASKS["s"]["status"] == "stopped"


def test_restore_skips_corrupt_files(isolated):
    (isolated / "bad.json").write_text("not json")
    (isolated / "good.json").write_text(json.dumps({"id": "g", "status": "done"}))
    main_mod._restore_tasks()
    assert set(main_mod.TASKS) == {"g"}
