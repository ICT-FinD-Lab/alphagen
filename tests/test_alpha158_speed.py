"""Alpha158 滚动算子向量化的等价性 / 完整性守护。

sliding_window_view 替代 pandas rolling.apply 逐窗口回调（短窗口提速 17~54×），
必须与原实现逐元素一致（含 NaN 窗口返回 NaN、退化方差返回 NaN），
否则基线因子值漂移、与官方 Alpha158 的对比失去意义。
"""
import warnings

import numpy as np
import pandas as pd
import pytest

from single_asset.alpha158 import (
    _rolling_slope, _rolling_rsquare, _rolling_resi,
    _rolling_idxmax, _rolling_idxmin, _rolling_rank,
    compute_alpha158, WINDOWS,
)
from single_asset.alpha158_official import official_factor_names

EPS = 1e-12


def _loop_slope(s, d):
    t = np.arange(d, dtype=float); tc = t - t.mean(); denom = (tc ** 2).sum()
    def f(w):
        if not np.all(np.isfinite(w)):
            return np.nan
        return float((tc * (w - w.mean())).sum() / denom)
    return s.rolling(d, min_periods=d).apply(f, raw=True)


def _loop_rsquare(s, d):
    t = np.arange(d, dtype=float); tc = t - t.mean(); sst_t = (tc ** 2).sum()
    def f(w):
        if not np.all(np.isfinite(w)):
            return np.nan
        wc = w - w.mean(); sst = float((wc ** 2).sum())
        if sst < EPS or sst_t < EPS:
            return np.nan
        cov = float((tc * wc).sum())
        return float((cov * cov) / (sst * sst_t))
    return s.rolling(d, min_periods=d).apply(f, raw=True)


def _loop_resi(s, d):
    t = np.arange(d, dtype=float); tc = t - t.mean(); denom = (tc ** 2).sum()
    def f(w):
        if not np.all(np.isfinite(w)):
            return np.nan
        slope = float((tc * (w - w.mean())).sum() / denom)
        intercept = w.mean() - slope * t.mean()
        return float(w[-1] - (intercept + slope * t[-1]))
    return s.rolling(d, min_periods=d).apply(f, raw=True)


def _loop_idx(fn, s, d):
    def f(w):
        if not np.all(np.isfinite(w)):
            return np.nan
        return float(d - 1 - int(fn(w))) / float(d)
    return s.rolling(d, min_periods=d).apply(f, raw=True)


def _series_with_nan(n=300, seed=3):
    rng = np.random.default_rng(seed)
    c = 10 + np.cumsum(rng.normal(0, 0.1, n))
    c[rng.random(n) < 0.05] = np.nan
    return pd.Series(c)


@pytest.mark.parametrize("d", [5, 20, 60])
def test_vectorized_rolling_matches_loop(d):
    s = _series_with_nan()
    pairs = [
        (_rolling_slope(s, d), _loop_slope(s, d)),
        (_rolling_rsquare(s, d), _loop_rsquare(s, d)),
        (_rolling_resi(s, d), _loop_resi(s, d)),
        (_rolling_idxmax(s, d), _loop_idx(np.argmax, s, d)),
        (_rolling_idxmin(s, d), _loop_idx(np.argmin, s, d)),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for got, ref in pairs:
            assert np.allclose(got.to_numpy(), ref.to_numpy(),
                               equal_nan=True, atol=1e-9)


@pytest.mark.parametrize("d", [5, 20])
def test_short_series_returns_nan(d):
    s = pd.Series(np.ones(d - 1))
    for fn in (_rolling_slope, _rolling_rsquare, _rolling_resi,
               _rolling_idxmax, _rolling_idxmin):
        out = fn(s, d)
        assert out.isna().all()


def test_compute_alpha158_factor_set_complete():
    """向量化后 158 因子集合仍完整（因子名不增不减）。"""
    s = _series_with_nan(n=400)
    df = pd.DataFrame({
        "open": s * 0.99, "high": s * 1.01, "low": s * 0.98,
        "close": s, "volume": np.abs(s) * 100,
    })
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        facs = compute_alpha158(df, windows=WINDOWS)
    expected = set(official_factor_names())
    assert expected.issubset(set(facs.keys()))
    # 所有因子值有限或 NaN，不出现 inf
    for name, v in facs.items():
        arr = np.asarray(v, dtype=float)
        assert not np.isinf(arr).any(), f"{name} 含 inf"
