"""日志增强守护测试（回测轨迹 + 挖掘结构化日志 + 日志下载）。

覆盖三条铁律：
  1. 结构化日志 format/parse 互为逆、非结构化行兜底为 RAW；
  2. 回测 /api/backtest/run 返回 logs + trace（阶段耗时、信号/成本中间量）；
  3. 日志下载端点鉴权与路径安全；前端 api.ts 已封装（覆盖契约另测）。
"""
import pytest
from fastapi.testclient import TestClient

from alphagen.utils.mining_log import (
    format_log_line, parse_log_line, MiningLogger, VALID_LEVELS,
)
from web.api.runlog import StageTracer, make_trace
from web.api.main import app

client = TestClient(app)


# ---------------------------------------------------------------------------
# 1. 结构化日志格式/解析
# ---------------------------------------------------------------------------
def test_format_parse_roundtrip():
    ts = "2026-12-15T09:16:16.123"
    line = format_log_line("INFO", "policy", "使用策略网络 lstm", elapsed_ms=12.4, ts=ts)
    entry = parse_log_line(line)
    assert entry["ts"] == ts
    assert entry["level"] == "INFO"
    assert entry["stage"] == "policy"
    assert entry["msg"] == "使用策略网络 lstm"
    assert entry["elapsed_ms"] == 12
    assert entry["structured"] is True


@pytest.mark.parametrize("level", list(VALID_LEVELS))
def test_all_levels_parse(level):
    entry = parse_log_line(format_log_line(level, "eval", "msg", ts="t"))
    assert entry["level"] == level


def test_raw_line_falls_back():
    entry = parse_log_line("  2000/100000 [bar] raw SB3 output")
    assert entry["level"] == "RAW"
    assert entry["structured"] is False
    assert entry["msg"] == "  2000/100000 [bar] raw SB3 output"


def test_traceback_line_not_lost():
    line = "Traceback (most recent call last):"
    assert parse_log_line(line)["msg"] == line


def test_unknown_level_becomes_info_on_emit():
    line = format_log_line("VERBOSE", "x", "m", ts="t")
    assert "[INFO " in line


def test_mining_logger_emits_structured(capsys):
    mlog = MiningLogger(stage="rl")
    mlog.info("hello", stage="policy")
    out = capsys.readouterr().out.strip()
    entry = parse_log_line(out)
    assert entry["level"] == "INFO" and entry["stage"] == "policy"
    assert entry["structured"] is True
    assert entry["elapsed_ms"] is not None


# ---------------------------------------------------------------------------
# 2. StageTracer / make_trace
# ---------------------------------------------------------------------------
def test_stage_tracer_ordering():
    t = StageTracer()
    t.mark("a", "detail-a")
    t.mark("b", "detail-b")
    ev = t.dump()
    assert [e["stage"] for e in ev] == ["a", "b"]
    assert ev[0]["ms"] <= ev[1]["ms"]
    assert all(e["step_ms"] >= 0 for e in ev)


def test_make_trace_structure():
    import numpy as np
    trace = make_trace(
        expression="X", n_days=100,
        signal=np.array([1.0, 2.0, np.nan]), pos=np.array([0.5, -0.5]),
        turnover=np.array([0.1, 0.2]), cost=np.array([0.001, 0.002]),
        strat_ret=np.array([0.01, -0.01]),
        metrics={"sharpe": 1.23456}, z_clip=3.0, open_cost=0.0015,
        close_cost=0.0015, ann=252, events=StageTracer().dump(),
    )
    assert trace["signal"]["n_finite"] == 2
    assert trace["signal"]["n_total"] == 3
    assert trace["position"]["min"] == -0.5
    assert set(trace["params"]) == {"z_clip", "open_cost", "close_cost", "ann"}


# ---------------------------------------------------------------------------
# 3. API 端点
# ---------------------------------------------------------------------------
def test_backtest_returns_logs_and_trace():
    d = client.post(
        "/api/backtest/run",
        json={"expression": "Sub(Div(Ref($close,20),$close),1)", "data": "",
              "params": {}},
    ).json()
    assert d["ok"] is True, d.get("error")
    assert isinstance(d.get("logs"), list) and len(d["logs"]) >= 4
    tr = d["trace"]
    assert tr["n_days"] > 0
    assert any(e["stage"] == "compute_metrics" for e in tr["events"])
    assert tr["signal"]["n_finite"] > 0
    assert tr["cost"]["sum"] >= 0


def test_train_log_download_rejects_traversal():
    for bad in ("..", "a/b", "a\\b", ""):
        r = client.get(f"/api/train/log/{bad}")
        assert r.status_code in (400, 404, 422)


def test_train_log_download_missing_returns_404():
    r = client.get("/api/train/log/nonexistent_task_xyz")
    assert r.status_code == 404
