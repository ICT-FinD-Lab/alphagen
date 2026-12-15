"""Naive 买入持有基线单测：净值指标、单标的/横截面口径、CLI 落盘。"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from single_asset.naive_baseline import (
    equity_metrics, main, run_cross_naive, run_single_naive,
)

N = 120


def _single_csv(tmp_path, close: np.ndarray, name: str = "single.csv") -> str:
    close = np.asarray(close, dtype=float)
    dates = pd.date_range("2020-01-01", periods=len(close))
    df = pd.DataFrame({
        "date": dates, "open": close, "high": close * 1.01, "low": close * 0.99,
        "close": close, "volume": np.full(len(close), 1000.0),
    })
    path = tmp_path / name
    df.to_csv(path, index=False)
    return str(path)


def _panel_csv(tmp_path) -> str:
    dates = pd.date_range("2020-01-01", periods=N)
    frames = []
    for inst, slope in (("A", 1.0), ("B", 0.0)):
        close = 100.0 + slope * np.arange(N)
        frames.append(pd.DataFrame({
            "date": dates, "instrument": inst, "open": close,
            "high": close * 1.01, "low": close * 0.99, "close": close,
            "volume": 1000.0,
        }))
    path = tmp_path / "panel.csv"
    pd.concat(frames, ignore_index=True).to_csv(path, index=False)
    return str(path)


def test_equity_metrics_monotonic_and_drawdown():
    m = equity_metrics([1.0, 1.1, 1.2])
    assert m["total_return"] == pytest.approx(0.2)
    assert m["max_drawdown"] == 0.0
    assert m["n_points"] == 3

    m2 = equity_metrics([1.0, 1.2, 0.6, 0.9])
    assert m2["total_return"] == pytest.approx(-0.1)
    assert m2["max_drawdown"] == pytest.approx(-0.5)

    m3 = equity_metrics([1.0, 1.0, 1.0])
    assert m3["annual_vol"] == 0.0
    assert m3["sharpe"] == 0.0
    assert m3["max_drawdown"] == 0.0


def test_equity_metrics_short_and_nonfinite_safe():
    m = equity_metrics([1.0])
    assert m["total_return"] == 0.0 and m["sharpe"] == 0.0
    m2 = equity_metrics([1.0, np.nan, 1.2])
    assert m2["n_points"] == 2
    assert m2["total_return"] == pytest.approx(0.2)


def test_single_naive_up_and_down(tmp_path):
    up = _single_csv(tmp_path, 100.0 + np.arange(N))
    res = run_single_naive(up, target_horizon=5, save_dir=str(tmp_path / "out"))
    assert res["method"] == "naive" and res["mode"] == "single"
    assert res["oos_ic"] == 0.0 and res["oos_rank_ic"] == 0.0
    assert res["buy_price"] == pytest.approx(196.0)   # 默认 80% 切分点 close[96]
    assert res["last_price"] == pytest.approx(219.0)
    assert res["total_return"] == pytest.approx(219.0 / 196.0 - 1.0, abs=1e-6)
    assert res["n_oos"] == 24
    assert res["equity"][0] == pytest.approx(1.0)

    down = _single_csv(tmp_path, 220.0 - np.arange(N), name="down.csv")
    res2 = run_single_naive(down, target_horizon=5, save_dir=str(tmp_path / "out"))
    assert res2["total_return"] < 0
    assert res2["max_drawdown"] <= 0


def test_cross_naive_equal_weight_buy_hold(tmp_path):
    res = run_cross_naive(_panel_csv(tmp_path), target_horizon=5,
                          save_dir=str(tmp_path / "out"))
    assert res["method"] == "naive" and res["mode"] == "cross"
    assert res["n_instruments"] == 2
    assert res["oos_ic"] == 0.0
    # A: 196 -> 219（+11.7%），B 恒 100；等权买入不动 → 组合 ≈ +5.87%
    assert res["total_return"] == pytest.approx((219.0 / 196.0 + 1.0) / 2.0 - 1.0,
                                                abs=1e-6)
    assert res["equity"][0] == pytest.approx(1.0)


def test_naive_short_data_raises(tmp_path):
    f = _single_csv(tmp_path, [100, 101, 102, 103])
    with pytest.raises(ValueError, match="样本外有效价格不足"):
        run_single_naive(f, save_dir=str(tmp_path / "out"))


def test_naive_cli_writes_result(tmp_path, capsys):
    f = _single_csv(tmp_path, 100.0 + np.arange(N))
    out = tmp_path / "cli_out"
    res = main(["--mode", "single", "--data", f, "--save_dir", str(out)])
    assert res["method"] == "naive"
    assert "[RESULT_JSON]" in capsys.readouterr().out
    path = out / "naive_single.json"
    assert path.exists()
    saved = json.loads(path.read_text())
    assert saved["total_return"] == pytest.approx(res["total_return"])
    assert saved["compare_note"].startswith("Naive")
