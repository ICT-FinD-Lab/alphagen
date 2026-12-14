"""
白金迭代第 4 轮：修复"停止训练"的状态竞态。

原逻辑：train_stop 设 status=stopped，但 _run_task 在 proc.wait() 后无条件用 rc
覆盖为 failed（SIGTERM→rc=-15），且填充误导性 error。用户看到"已停止"后又变"失败"。
修复：train_stop 先置 stop_requested 标志，_run_task 据此保持 stopped。
"""
from __future__ import annotations

import sys
import time

import pytest
from fastapi.testclient import TestClient

from web.api import main as main_mod
from web.api.main import app

client = TestClient(app)


@pytest.fixture
def isolated_tasks(tmp_path, monkeypatch):
    monkeypatch.setattr(main_mod, "TASKS_DIR", tmp_path)
    monkeypatch.setattr(main_mod, "TASKS", {})
    yield


def _wait_done(task_id, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        t = main_mod.TASKS[task_id]
        if t["status"] in ("done", "failed", "stopped"):
            return t
        time.sleep(0.02)
    return main_mod.TASKS[task_id]


def test_stopped_task_keeps_stopped_status(isolated_tasks):
    """子进程被 SIGTERM 停止后，最终状态必须是 stopped 而非 failed。"""
    task_id = "test_stop_race"
    task = {
        "id": task_id, "status": "queued", "progress": 0.0,
        "log": [], "created_at": "2020-01-01T00:00:00",
    }
    main_mod.TASKS[task_id] = task
    cmd = [sys.executable, "-c", "import time; time.sleep(10)"]

    import threading
    th = threading.Thread(target=main_mod._run_task, args=(task_id, cmd, {}), daemon=True)
    th.start()
    # 等待进程启动并拿到 pid
    for _ in range(100):
        if task.get("pid") and task["status"] == "running":
            break
        time.sleep(0.02)
    assert task.get("pid"), "子进程未启动"

    resp = client.post(f"/api/train/stop/{task_id}").json()
    assert resp["status"] == "stopped"

    th.join(timeout=5)
    final = _wait_done(task_id)
    assert final["status"] == "stopped", (
        f"停止后状态被覆盖为 {final['status']}，error={final.get('error')}"
    )
    assert "error" not in final, "被主动停止不应填充失败原因"


def test_stop_already_exited_process(isolated_tasks):
    """进程已自然退出时 stop 不应 400，状态仍为 stopped（ProcessLookupError 容错）。"""
    task_id = "test_stop_exited"
    task = {"id": task_id, "status": "running", "pid": 999999, "progress": 0.0,
            "log": [], "created_at": "2020-01-01T00:00:00"}
    main_mod.TASKS[task_id] = task
    r = client.post(f"/api/train/stop/{task_id}")
    assert r.status_code == 200
    assert r.json()["status"] == "stopped"
    assert task["stop_requested"] is True


def test_normal_completion_still_done(isolated_tasks):
    """未触发 stop 的正常完成仍标记 done（竞态防护不影响主路径）。"""
    task_id = "test_normal_done"
    task = {"id": task_id, "status": "queued", "progress": 0.0,
            "log": [], "created_at": "2020-01-01T00:00:00"}
    main_mod.TASKS[task_id] = task
    cmd = [sys.executable, "-c", "print('hello'); print('2/2')"]
    import threading
    th = threading.Thread(target=main_mod._run_task, args=(task_id, cmd, {}), daemon=True)
    th.start()
    th.join(timeout=5)
    assert main_mod.TASKS[task_id]["status"] == "done"
    assert main_mod.TASKS[task_id]["returncode"] == 0
