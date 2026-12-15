"""
统一净值指标（total_return / max_drawdown / annual_return / sharpe）落盘守护。

背景：此前只有回测接口临时算过收益/回撤，各方法训练产物只落盘 IC，
导致方法对比「只有 IC 可比」，Naive 的收益下限意义无法体现。
本测试守护：
  1. 纯函数 signal_to_metrics 与回测页口径一致 + 边界（负净值不产生复数/NaN）；
  2. pool_backtest_metrics 用真实 SharedContext 跑 GP 后能算出有限指标；
  3. 各训练入口落盘 JSON 含 trade_metrics 字段。
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from single_asset.trade_metrics import signal_to_metrics, pool_backtest_metrics


def test_signal_to_metrics_perfect_positive():
    ret = np.array([0.01] * 40 + [-0.01] * 40)
    m = signal_to_metrics(ret, ret)  # 信号=收益 → 全对
    assert m["total_return"] > 0
    assert m["max_drawdown"] == 0.0
    assert m["win_rate"] == 1.0


def test_signal_to_metrics_zero_signal():
    ret = np.tile([0.01, -0.01], 20)
    m = signal_to_metrics(np.zeros_like(ret), ret)
    for k in ("sharpe", "annual_return", "total_return", "max_drawdown", "win_rate"):
        assert m[k] == 0.0


def test_signal_to_metrics_empty():
    m = signal_to_metrics([], [])
    assert m["total_return"] == 0.0


def test_signal_to_metrics_negative_equity_no_complex():
    # 连续大跌使净值趋零，年化收益必须为有限实数（钳到 -1），不得复数/NaN
    ret = np.full(200, -0.05)
    m = signal_to_metrics(ret, ret)
    assert np.isfinite(m["annual_return"])
    assert m["annual_return"] >= -1.0


def test_signal_to_metrics_cost_reduces_return():
    ret = np.tile([0.02, -0.01], 30)
    base = signal_to_metrics(ret, ret, open_cost=0, close_cost=0)
    costly = signal_to_metrics(ret, ret, open_cost=0.01, close_cost=0.01)
    assert costly["total_return"] < base["total_return"]


def test_pool_backtest_metrics_integration(tmp_path):
    """真实 SharedContext + GP 跑少量步，确认组合信号能算出有限指标。"""
    from single_asset.engine import SharedContext
    from alphagen.data.parser import ExpressionParser
    from alphagen.config import OPERATORS

    n = 160
    close = 100 + np.random.default_rng(1).normal(0, 1, n).cumsum()
    op = close + 0.3
    hi = np.maximum(op, close) + 0.4
    lo = np.minimum(op, close) - 0.4
    import pandas as pd
    df = pd.DataFrame({
        "open": op, "high": hi, "low": lo, "close": close,
        "volume": np.linspace(1000, 1200, n),
    }, index=pd.date_range("2021-01-01", periods=n, freq="D"))
    data_file = tmp_path / "demo.csv"
    df.to_csv(data_file)

    ctx = SharedContext(data=str(data_file), target_horizon=5, pool_capacity=4)
    parser = ExpressionParser(OPERATORS)
    for expr in [
        "Ref($close,5)", "Mean($close,10)", "Sub($close,Mean($close,20))",
        "Div($volume,Mean($volume,10))",
    ]:
        ctx.evaluate(parser.parse(expr))
    m = pool_backtest_metrics(ctx.pool, ctx.calc_test)
    assert ctx.pool.size >= 1
    for k in ("sharpe", "annual_return", "total_return", "max_drawdown", "win_rate"):
        assert np.isfinite(m[k]), (k, m)
    assert -1.0 <= m["max_drawdown"] <= 0.0


def test_gp_landing_includes_trade_metrics(tmp_path, monkeypatch):
    """GP 落盘 JSON 必须含真实 trade_metrics 与 method 标记。"""
    from single_asset import all_methods

    n = 160
    close = 100 + np.random.default_rng(2).normal(0, 1, n).cumsum()
    op = close + 0.3
    import pandas as pd
    df = pd.DataFrame({
        "open": op, "high": np.maximum(op, close) + 0.4,
        "low": np.minimum(op, close) - 0.4, "close": close,
        "volume": np.linspace(1000, 1200, n),
    }, index=pd.date_range("2021-01-01", periods=n, freq="D"))
    data_file = tmp_path / "demo.csv"
    df.to_csv(data_file)
    out_dir = tmp_path / "out"

    all_methods.main([
        "--method", "gp", "--data", str(data_file), "--steps", "8",
        "--population_size", "4", "--save_dir", str(out_dir),
    ])
    saved = json.loads((out_dir / "gp_pool.json").read_text())
    assert "trade_metrics" in saved
    assert set(saved["trade_metrics"]) == {
        "sharpe", "annual_return", "total_return", "max_drawdown", "win_rate"
    }
    assert saved["method"] == "gp"


METRIC_KEYS = {"sharpe", "annual_return", "total_return", "max_drawdown", "win_rate"}


def test_lgbm_single_landing_includes_trade_metrics(tmp_path):
    """LGBM single 落盘必须含真实 trade_metrics（回归守护）。"""
    from single_asset import alpha158_lgbm

    n = 260
    close = 100 + np.random.default_rng(3).normal(0, 1, n).cumsum()
    op = close + 0.3
    import pandas as pd
    df = pd.DataFrame({
        "open": op, "high": np.maximum(op, close) + 0.4,
        "low": np.minimum(op, close) - 0.4, "close": close,
        "volume": np.linspace(1000, 1200, n),
    }, index=pd.date_range("2021-01-01", periods=n, freq="D"))
    data_file = tmp_path / "demo.csv"
    df.to_csv(data_file)
    out_dir = tmp_path / "out"

    alpha158_lgbm.main([
        "--mode", "single", "--data", str(data_file),
        "--n_estimators", "10", "--save_dir", str(out_dir),
    ])
    saved = json.loads((out_dir / "alpha158_lgbm_single.json").read_text())
    assert "trade_metrics" in saved
    assert set(saved["trade_metrics"]) == METRIC_KEYS


def test_lgbm_cross_landing_includes_trade_metrics(tmp_path):
    """LGBM cross 落盘也必须含真实 trade_metrics（本轮补齐的盲区）。"""
    import pandas as pd
    from single_asset import alpha158_lgbm

    rng = np.random.default_rng(4)
    T, S = 150, 6
    dates = pd.bdate_range("2019-01-01", periods=T).strftime("%Y-%m-%d")
    rows = []
    for s in range(S):
        p = 10 + s + np.cumsum(rng.normal(0, 0.08, T))
        rows.append(pd.DataFrame({
            "date": dates, "instrument": f"S{s}",
            "open": p * 0.99, "high": p * 1.02, "low": p * 0.97,
            "close": p, "volume": (np.arange(T) + 100).astype(float),
        }))
    panel = tmp_path / "panel.csv"
    pd.concat(rows, ignore_index=True).to_csv(panel, index=False)
    out_dir = tmp_path / "out"

    alpha158_lgbm.main([
        "--mode", "cross", "--data", str(panel), "--min_stocks", "4",
        "--n_estimators", "10", "--save_dir", str(out_dir),
    ])
    saved = json.loads((out_dir / "alpha158_lgbm_cross.json").read_text())
    assert saved["mode"] == "cross"
    assert "trade_metrics" in saved
    assert set(saved["trade_metrics"]) == METRIC_KEYS
    for k in METRIC_KEYS:
        assert np.isfinite(saved["trade_metrics"][k]), (k, saved["trade_metrics"])
