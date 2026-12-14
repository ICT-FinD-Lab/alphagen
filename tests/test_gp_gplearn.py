"""
官方 gplearn GP 引擎测试。

守护：
  * gplearn program 树 -> AlphaGen 前缀表达式翻译的正确性（含边界/非法输入）
  * 预计算特征库覆盖双口径所需算子
  * 引擎在 single / cross 两种口径下都能真实产出因子池（端到端）
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphagen.config import OPERATORS
from alphagen.data.parser import ExpressionParser
from single_asset.gp_gplearn import (
    build_feature_library, program_to_alphaexpr, run_gp_official, _feature_values,
)


@pytest.fixture(scope="module")
def feature_exprs():
    return build_feature_library([5, 20])


# ---------------------------------------------------------------------------
# 1. program 树翻译
# ---------------------------------------------------------------------------
def test_translate_basic(feature_exprs):
    assert program_to_alphaexpr("add(X1, X2)", feature_exprs) == "Add($close,$high)"
    assert program_to_alphaexpr("X0", feature_exprs) == "$open"
    assert program_to_alphaexpr("-0.254", feature_exprs) == "-0.254"


def test_translate_nested(feature_exprs):
    out = program_to_alphaexpr("sub(div(X1, X6), 0.5)", feature_exprs)
    assert out == "Sub(Div($close,Ref($close,5)),0.5)"
    # 结果必须能被 AlphaGen parser 解析成合法 Expression
    expr = ExpressionParser(OPERATORS).parse(out)
    assert expr is not None


def test_translate_unary(feature_exprs):
    out = program_to_alphaexpr("mul(abs(X0), X1)", feature_exprs)
    assert out == "Mul(Abs($open),$close)"
    ExpressionParser(OPERATORS).parse(out)


@pytest.mark.parametrize("bad", [
    "foo(X1,X2)",   # 未知函数
    "X999",         # 列越界
    "add(X1,",      # 缺右括号
    "add(X1)",      # 参数个数不匹配
])
def test_translate_rejects_invalid(feature_exprs, bad):
    with pytest.raises(ValueError):
        program_to_alphaexpr(bad, feature_exprs)


def test_translate_all_features_parseable(feature_exprs):
    """每个预计算特征列翻译出的终端都能被 parser 解析。"""
    parser = ExpressionParser(OPERATORS)
    for expr_str in feature_exprs:
        e = parser.parse(expr_str)
        assert e is not None


# ---------------------------------------------------------------------------
# 2. 预计算特征数值
# ---------------------------------------------------------------------------
def test_feature_values_shapes():
    T, F, N = 100, 6, 1
    arr = np.random.default_rng(0).normal(10, 1, (T, F, N))
    for e in build_feature_library([5, 20]):
        v = _feature_values(e, arr)
        assert v.shape == (T, N), e


# ---------------------------------------------------------------------------
# 3. 端到端：single / cross 双口径（极小配置，快速）
# ---------------------------------------------------------------------------
def _write_single_csv(path):
    rng = np.random.default_rng(0)
    T = 160
    close = 10 + np.cumsum(rng.normal(0, 0.1, T))
    df = pd.DataFrame({
        "date": pd.bdate_range("2020-01-01", periods=T).strftime("%Y-%m-%d"),
        "open": close * 0.99, "high": close * 1.02, "low": close * 0.97,
        "close": close, "volume": (np.arange(T) + 100).astype(float),
    })
    df.to_csv(path, index=False)


def test_gp_single_end_to_end(tmp_path):
    from single_asset.engine import SharedContext
    data = tmp_path / "single.csv"
    _write_single_csv(data)
    ctx = SharedContext(data=str(data), mode="single", pool_capacity=6,
                        target_horizon=5, max_backtrack_days=30, seed=0)
    result = run_gp_official(ctx, generations=1, population_size=16,
                             tournament_size=8, init_depth_min=1, init_depth_max=2,
                             windows=[5, 10], seed=0)
    assert result["mode"] == "single"
    assert result["pool_size"] > 0


def test_gp_cross_end_to_end(tmp_path):
    from single_asset.engine import SharedContext
    rng = np.random.default_rng(1)
    T, S = 120, 6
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
    ctx = SharedContext(data=str(panel), mode="cross", min_stocks=4,
                        pool_capacity=6, target_horizon=5,
                        max_backtrack_days=30, seed=0)
    result = run_gp_official(ctx, generations=1, population_size=16,
                             tournament_size=8, init_depth_min=1, init_depth_max=2,
                             windows=[5, 10], seed=0)
    assert result["mode"] == "cross"
    assert result["n_stocks"] >= 4
    assert result["pool_size"] > 0
