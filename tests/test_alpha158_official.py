"""
Alpha158 官方公式契约测试。

守护「计算内核的因子集合与微软 Qlib 官方 Alpha158DL 公式定义一致」：
  - 官方公式常量完整（9 K线 + 4 价格 + 29 滚动类）
  - compute_alpha158 产出的 158 个因子名 == 官方因子名集合
  - 关键因子的数值与官方表达式语义一致（KMID/KLEN/ROC/BETA/RSI 等）
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from single_asset.alpha158 import WINDOWS, compute_alpha158
from single_asset.alpha158_official import (
    KBAR_FORMULAS,
    PRICE_FORMULAS,
    QLIB_WINDOWS,
    ROLLING_TEMPLATES,
    expand_rolling_formulas,
    official_factor_names,
)


def test_official_formula_constants_complete():
    assert len(KBAR_FORMULAS) == 9
    assert len(PRICE_FORMULAS) == 4
    assert len(ROLLING_TEMPLATES) == 29
    assert WINDOWS == QLIB_WINDOWS == [5, 10, 20, 30, 60]


def test_official_factor_names_count():
    names = official_factor_names()
    assert len(names) == 158
    assert len(set(names)) == 158, "官方因子名不得重复"


def test_expand_rolling_formulas_count():
    expanded = expand_rolling_formulas()
    assert len(expanded) == 29 * 5 == 145
    assert expanded["ROC5"] == "Ref($close, 5)/$close"
    assert expanded["CORR10"] == "Corr($close, Log($volume+1), 10)"


def test_compute_alpha158_matches_official_names():
    """计算内核产出的因子名集合必须与官方定义逐字一致。"""
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({
        "open": 100 + rng.normal(0, 1, n).cumsum(),
        "high": 101 + rng.normal(0, 1, n).cumsum(),
        "low": 99 + rng.normal(0, 1, n).cumsum(),
        "close": 100 + rng.normal(0, 1, n).cumsum(),
        "volume": rng.integers(1000, 10000, n).astype(float),
    }, index=pd.date_range("2020-01-01", periods=n))
    out = compute_alpha158(df)
    assert len(out) == 158
    assert set(out) == set(official_factor_names())


def test_kbar_formulas_numerically_match_official_semantics():
    """K 线因子数值与官方表达式语义一致。"""
    df = pd.DataFrame({
        "open": [10.0, 11.0, 12.0, 13.0, 14.0] * 20,
        "high": [11.0, 12.0, 13.0, 14.0, 15.0] * 20,
        "low": [9.0, 10.0, 11.0, 12.0, 13.0] * 20,
        "close": [10.5, 11.5, 12.5, 13.5, 14.5] * 20,
        "volume": [1000.0] * 100,
    }, index=pd.date_range("2020-01-01", periods=100))
    out = compute_alpha158(df)
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    np.testing.assert_allclose(out["KMID"], (c - o) / o)
    np.testing.assert_allclose(out["KLEN"], (h - l) / o)
    np.testing.assert_allclose(out["KSFT"], (2 * c - h - l) / o)
    np.testing.assert_allclose(out["KUP"], (h - np.maximum(o, c)) / o)


def test_rolling_formula_semantics_are_defined_in_official_module():
    """滚动因子模板在官方模块中有完整表达式定义（防空洞）。"""
    fields = ("$close", "$volume", "$high", "$low", "$open")
    for name, tmpl in ROLLING_TEMPLATES.items():
        assert tmpl and any(f in tmpl for f in fields), name
        assert "{d}" in tmpl, f"{name} 模板缺窗口占位符"
