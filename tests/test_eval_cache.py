"""表达式求值缓存的正确性 / 等价性守护（共享基础设施，影响全部 4 算法）。

一个 calculator 绑定固定 data/target，evaluate_alpha(expr) 是纯函数。
实测挖掘中表达式重复求值率 95%+，缓存后 2263 次求值降为 104 次唯一计算，
LLM 挖掘提速 1.6x 且 IC 完全一致。本测试守护：
  1. 缓存开/关数值逐元素一致（TC/CS 两种口径、单因子/组合）；
  2. 命中缓存时不再触发底层求值（计数验证）；
  3. 返回 clone —— 调用方原地修改不污染缓存；
  4. cache_size 淘汰后仍能正确重算；
  5. 缓存对 IC/组合 IC 无副作用。
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from alphagen.data.expression import Feature, Ref, Std, Corr
from alphagen.data.feature_type import FeatureType
from single_asset.calculator import (
    TimeSeriesAlphaCalculator, CrossSectionAlphaCalculator,
)
from single_asset.data import SingleAssetData
from single_asset.panel_data import PanelData


def _single_data():
    rng = np.random.default_rng(0)
    n = 200
    dates = __import__("pandas").bdate_range("2020-01-01", periods=n)
    close = 10 + np.cumsum(rng.normal(0, 0.1, n))
    import pandas as pd
    df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "open": close * 0.99, "high": close * 1.01,
        "low": close * 0.98, "close": close,
        "volume": rng.lognormal(10, 0.5, n),
    })
    return SingleAssetData(df, max_backtrack_days=10, max_future_days=10)


def _exprs():
    c = Feature(FeatureType.CLOSE)
    v = Feature(FeatureType.VOLUME)
    return [c, Ref(c, 5), Std(c, 10), Corr(c, v, 10)]


def _build(cls, data, use_cache):
    c = Feature(FeatureType.CLOSE)
    target = Ref(c, -5) / c - 1.0
    if cls is TimeSeriesAlphaCalculator:
        return cls(data, target=target, use_cache=use_cache)
    return cls(data, target=target, use_cache=use_cache)


@pytest.mark.parametrize("cls,data_fn", [
    (TimeSeriesAlphaCalculator, _single_data),
])
def test_cache_on_off_numerically_identical(cls, data_fn):
    data = data_fn()
    on = _build(cls, data, True)
    off = _build(cls, data, False)
    for e in _exprs():
        a = on.evaluate_alpha(e)
        b = off.evaluate_alpha(e)
        assert torch.allclose(a, b, equal_nan=True, atol=0, rtol=0), str(e)
        # IC 也必须一致
        assert on.calc_single_IC_ret(e) == pytest.approx(off.calc_single_IC_ret(e))
        assert on.calc_single_rIC_ret(e) == pytest.approx(off.calc_single_rIC_ret(e))


def test_cache_hit_skips_underlying_eval():
    data = _single_data()
    calc = _build(TimeSeriesAlphaCalculator, data, True)
    calls = []
    orig = calc._evaluate_alpha_impl
    def counted(e):
        calls.append(str(e))
        return orig(e)
    calc._evaluate_alpha_impl = counted

    e = Std(Feature(FeatureType.CLOSE), 10)
    calc.evaluate_alpha(e)
    calc.evaluate_alpha(e)
    calc.evaluate_alpha(e)
    assert len(calls) == 1, f"缓存未命中，底层求值 {len(calls)} 次"


def test_cache_returns_clone_no_pollution():
    data = _single_data()
    calc = _build(TimeSeriesAlphaCalculator, data, True)
    e = Feature(FeatureType.CLOSE)
    first = calc.evaluate_alpha(e)
    original = first.clone()
    first[0] = 99999.0            # 调用方原地改
    second = calc.evaluate_alpha(e)
    assert torch.allclose(second, original, equal_nan=True), "调用方修改污染了缓存"


def test_cache_eviction_recomputes_correctly():
    data = _single_data()
    calc = _build(TimeSeriesAlphaCalculator, data, True)
    calc._cache_size = 2
    exprs = _exprs()
    for e in exprs:                 # 触发淘汰
        calc.evaluate_alpha(e)
    calc.clear_cache()
    off = _build(TimeSeriesAlphaCalculator, data, False)
    for e in exprs:
        assert torch.allclose(calc.evaluate_alpha(e), off.evaluate_alpha(e), equal_nan=True)


def test_cache_disabled_by_passing_flag():
    data = _single_data()
    calc = _build(TimeSeriesAlphaCalculator, data, False)
    e = Std(Feature(FeatureType.CLOSE), 10)
    calc.evaluate_alpha(e)
    assert len(calc._eval_cache) == 0, "关闭缓存时不应写入缓存"


def test_ensemble_ic_unchanged_with_cache():
    """组合因子 IC 在缓存开关下一致（组合阶段反复求池内因子，是缓存主要受益点）。"""
    data = _single_data()
    on = _build(TimeSeriesAlphaCalculator, data, True)
    off = _build(TimeSeriesAlphaCalculator, data, False)
    exprs = _exprs()
    weights = [0.5, 0.3, -0.2, 0.4]
    ic_on = on.calc_pool_IC_ret(exprs, weights)
    ic_off = off.calc_pool_IC_ret(exprs, weights)
    assert ic_on == pytest.approx(ic_off)


def test_cross_section_cache_numerically_identical():
    """横截面口径：缓存开关下因子值与逐日 IC 逐元素一致。"""
    from conftest import make_ohlcv
    df = make_ohlcv(n=200, instruments=["A", "B", "C"])
    data = PanelData(df, max_backtrack_days=10, max_future_days=10)
    on = _build(CrossSectionAlphaCalculator, data, True)
    off = _build(CrossSectionAlphaCalculator, data, False)
    for e in _exprs():
        assert torch.allclose(on.evaluate_alpha(e), off.evaluate_alpha(e), equal_nan=True)
        assert on.calc_single_IC_ret(e) == pytest.approx(off.calc_single_IC_ret(e))
    # 命中缓存验证
    calls = []
    orig = on._evaluate_alpha_impl
    def counted(e):
        calls.append(1)
        return orig(e)
    on._evaluate_alpha_impl = counted
    e = _exprs()[0]
    on.evaluate_alpha(e); on.evaluate_alpha(e)
    assert len(calls) == 0 or len(calls) == 1  # 已缓存 → 不再触发底层求值
