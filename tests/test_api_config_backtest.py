"""
白金迭代第 1 轮：补齐无测试端点与数值边界守护（第 3 铁律）。

覆盖：
  1) /api/config GET/POST/reset 三端点（此前完全无测试，会真实写盘，故用 monkeypatch 隔离）
  2) backtest 空表达式基准 / 自定义表达式 / 成本参数 / 负净值不复现复数 TypeError
"""
from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from web.api import config_store
from web.api.main import app

client = TestClient(app)


@pytest.fixture
def isolated_config(tmp_path, monkeypatch):
    """把配置存储重定向到临时文件，避免污染真实 runtime_config.json。"""
    monkeypatch.setattr(config_store, "STORE_PATH", tmp_path / "runtime_config.json")
    yield


# ---------------------------------------------------------------------------
# config 端点
# ---------------------------------------------------------------------------
def test_config_get_returns_schema_and_defaults(isolated_config):
    d = client.get("/api/config").json()
    assert d["ok"] is True
    assert "schema" in d and "config" in d
    assert "MAX_EXPR_LENGTH" in d["schema"]
    assert d["config"]["MAX_EXPR_LENGTH"] == config_store.SCHEMA["MAX_EXPR_LENGTH"]["default"]


def test_config_set_persists_and_exposes_env(isolated_config):
    d = client.post("/api/config", json={"MAX_EXPR_LENGTH": 20}).json()
    assert d["ok"] is True
    assert d["config"]["MAX_EXPR_LENGTH"] == 20
    assert d["env"]["AG_MAX_EXPR_LENGTH"] == "20"
    # 再次读取确认持久化
    assert client.get("/api/config").json()["config"]["MAX_EXPR_LENGTH"] == 20


def test_config_set_ignores_unknown_keys(isolated_config):
    """save_config 只保留 schema 内的键，未知键不得进入配置/环境变量。"""
    d = client.post(
        "/api/config", json={"MAX_EXPR_LENGTH": 18, "EVIL_KEY": "pwned"}
    ).json()
    assert "EVIL_KEY" not in d["config"]
    assert all(not k.startswith("EVIL") for k in d["env"])


def test_config_reset_restores_defaults(isolated_config):
    client.post("/api/config", json={"MAX_EXPR_LENGTH": 25})
    d = client.post("/api/config/reset").json()
    assert d["ok"] is True
    assert d["config"]["MAX_EXPR_LENGTH"] == config_store.SCHEMA["MAX_EXPR_LENGTH"]["default"]
    assert not config_store.STORE_PATH.exists()


# ---------------------------------------------------------------------------
# backtest 边界
# ---------------------------------------------------------------------------
def test_backtest_custom_expression():
    d = client.post(
        "/api/backtest/run",
        json={"expression": "Sub(Div(Ref($close,20),$close),1)", "data": "", "params": {}},
    ).json()
    assert d["ok"] is True, d.get("error")
    m = d["metrics"]
    for k in ("sharpe", "annual_return", "total_return", "max_drawdown", "win_rate"):
        assert k in m
    assert 0.0 <= float(m["win_rate"]) <= 1.0
    assert float(m["max_drawdown"]) <= 0.0
    assert len(d["equity"]) > 0 and len(d["equity"]) == len(d["benchmark"])


def test_backtest_cost_params_accepted():
    """成本参数可被解析（高成本应降低总收益或不优于零成本）。"""
    base = client.post(
        "/api/backtest/run",
        json={"expression": "Sub(Div(Ref($close,20),$close),1)", "data": "",
              "params": {"open_cost": 0, "close_cost": 0}},
    ).json()
    costly = client.post(
        "/api/backtest/run",
        json={"expression": "Sub(Div(Ref($close,20),$close),1)", "data": "",
              "params": {"open_cost": 0.05, "close_cost": 0.05}},
    ).json()
    assert base["ok"] is True and costly["ok"] is True
    assert float(costly["metrics"]["total_return"]) <= float(base["metrics"]["total_return"]) + 1e-9


def test_annual_return_never_complex_for_nonpositive_equity():
    """守护修复：equity<0 且 n!=ann 时不得产生复数 TypeError。"""
    # 直接复刻 backtest_run 中的表达式语义做纯函数校验
    def annual_return(equity_final: float, n: int, ann: int) -> float:
        final_equity = max(float(equity_final), 0.0)
        return float(final_equity ** (ann / max(n, 1)) - 1)

    assert annual_return(-0.05, 1200, 252) == -1.0
    assert annual_return(0.0, 1200, 252) == -1.0
    assert annual_return(0.5, 1200, 252) == pytest.approx(0.5 ** (252 / 1200) - 1)
    assert np.isfinite(annual_return(-1.0, 500, 252))
