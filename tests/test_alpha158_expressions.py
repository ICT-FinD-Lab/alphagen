"""Alpha158 因子「可解析表达式 + 数值等价」契约测试。

守护三件事：
  1. 158 个官方因子都有对应的 AlphaGen 前缀表达式，且全部能被 parser 解析；
  2. 这些表达式的求值结果与 pandas/numpy 基线内核 compute_alpha158() 逐因子一致
     （含 NaN 掩码一致，避免「名字对上了但数值漂移」）；
  3. 不靠新增 FeatureType 通道实现——FeatureType 仍只有 11 个叶子特征。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from alphagen.data import expression as E
from alphagen.data.feature_type import FeatureType
from alphagen.data.parser import ExpressionParser
from single_asset.alpha158 import compute_alpha158
from single_asset.alpha158_official import (
    alpha158_expressions,
    official_factor_names,
)
from single_asset.data import SingleAssetData
from web.api.catalog import EXPRESSION_PRESETS


def _sample_frame(n: int = 280, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 + rng.normal(0, 1, n).cumsum()
    op = close + rng.normal(0, 0.3, n)
    hi = np.maximum(op, close) + np.abs(rng.normal(0, 0.4, n))
    lo = np.minimum(op, close) - np.abs(rng.normal(0, 0.4, n))
    vo = rng.lognormal(10, 0.5, n)
    return pd.DataFrame(
        {"open": op, "high": hi, "low": lo, "close": close, "volume": vo},
        index=pd.date_range("2020-01-01", periods=n),
    )


def test_alpha158_expressions_cover_all_official_names():
    exprs = alpha158_expressions()
    assert len(exprs) == 158
    assert set(exprs) == set(official_factor_names())
    assert "{d}" not in "".join(exprs.values()), "窗口占位符必须全部展开"


def test_all_alpha158_expressions_parse():
    parser = ExpressionParser(E.Operators, ignore_case=True,
                              non_positive_time_deltas_allowed=True)
    bad = []
    for name, expr in alpha158_expressions().items():
        try:
            parser.parse(expr)
        except Exception as ex:              # pragma: no cover - 失败时给出可读清单
            bad.append((name, str(ex)))
    assert bad == [], f"无法解析的 Alpha158 表达式: {bad[:10]}"


def test_alpha158_expression_values_match_pandas_kernel():
    """逐因子比较表达式求值与 Alpha158 pandas 内核（含 NaN 掩码）。"""
    df = _sample_frame()
    backtrack = 100
    expected = compute_alpha158(df)
    data = SingleAssetData(df, max_backtrack_days=backtrack, max_future_days=0)
    parser = ExpressionParser(E.Operators, ignore_case=True,
                              non_positive_time_deltas_allowed=True)

    for name, expr in alpha158_expressions().items():
        got = parser.parse(expr).evaluate(data).squeeze(-1).detach().cpu().numpy()
        exp = expected[name].iloc[backtrack:backtrack + data.n_days].to_numpy()

        # NaN 位置必须一致：滚动窗口未成熟 / 退化方差不能一边有值一边 NaN
        assert np.array_equal(np.isfinite(got), np.isfinite(exp)), name

        mask = np.isfinite(exp)
        if mask.any():
            np.testing.assert_allclose(
                got[mask], exp[mask], rtol=1e-3, atol=1e-4,
                err_msg=f"Alpha158 因子 {name} 表达式与内核数值不一致",
            )


def test_catalog_exposes_every_alpha158_factor_as_preset():
    names = {p["name"] for p in EXPRESSION_PRESETS}
    for factor in official_factor_names():
        assert f"Alpha158 · {factor}" in names, f"前端预设缺少 Alpha158 · {factor}"
    assert len(EXPRESSION_PRESETS) >= 158


def test_alpha158_did_not_expand_feature_channels():
    """Alpha158 以算子+预设接入，不得偷偷新增行情特征通道。"""
    assert len(FeatureType) == 11
    assert int(FeatureType.TR) == 10
    assert set(f.name.lower() for f in FeatureType) == {
        "open", "close", "high", "low", "volume", "vwap",
        "amount", "return", "turnover_rate", "adj_close", "tr",
    }


# ---------------------------------------------------------------------------
# 新增原子算子的语义单测（Qlib Alpha158 口径）
# ---------------------------------------------------------------------------
def test_slope_rsquare_resi_on_perfect_line():
    w = torch.tensor([[[1.0, 3.0, 5.0, 7.0, 9.0]]])  # 斜率 2，R²=1，残差 0
    assert E.Slope(0.0, 5)._apply(w).item() == pytest.approx(2.0)
    assert E.Rsquare(0.0, 5)._apply(w).item() == pytest.approx(1.0)
    assert E.Resi(0.0, 5)._apply(w).item() == pytest.approx(0.0, abs=1e-6)


def test_quantile20_80_linear_interpolation():
    w = torch.tensor([[[1.0, 2.0, 3.0, 4.0, 5.0]]])
    assert E.Quantile20(0.0, 5)._apply(w).item() == pytest.approx(1.8)
    assert E.Quantile80(0.0, 5)._apply(w).item() == pytest.approx(4.2)


def test_tsrank_direction_matches_qlib():
    w = torch.tensor([[[3.0, 1.0, 5.0, 2.0, 4.0, 5.0]]])
    # 当前值=5（窗口最大）→ 排名 1；当前值=1（窗口最小）→ 1/6
    out = E.TSRank(0.0, 6)._apply(w)
    assert out.item() == pytest.approx(1.0)


def test_idxmax_idxmin_return_days_not_normalized():
    w = torch.tensor([[[3.0, 1.0, 5.0, 2.0, 4.0]]])
    # 最大值在 index=2 → 距今天数 5-1-2=2；最小值在 index=1 → 3
    assert E.IdxMax(0.0, 5)._apply(w).item() == 2
    assert E.IdxMin(0.0, 5)._apply(w).item() == 3


def test_new_alpha158_operators_parse_and_three_way_consistent():
    from alphagen.config import OPERATORS as CONFIG_OPERATORS, _OPERATOR_BY_NAME
    from web.api.catalog import OPERATORS as CATALOG_OPERATORS

    parser = ExpressionParser(E.Operators, ignore_case=True)
    for expr, cls in (
        ("Slope($close,20)", E.Slope),
        ("Rsquare($close,20)", E.Rsquare),
        ("Resi($close,20)", E.Resi),
        ("Quantile20($close,20)", E.Quantile20),
        ("Quantile80($close,20)", E.Quantile80),
        ("TSRank($close,20)", E.TSRank),
        ("IdxMax($high,20)", E.IdxMax),
        ("IdxMin($low,20)", E.IdxMin),
    ):
        assert isinstance(parser.parse(expr), cls)

    names = {c.__name__ for c in E.Operators}
    assert names == {c.__name__ for c in CONFIG_OPERATORS}
    assert names == {o["name"] for o in CATALOG_OPERATORS}
    assert names == set(_OPERATOR_BY_NAME)
    assert len(names) == 44
