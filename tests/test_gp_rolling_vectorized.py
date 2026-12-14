"""GP 预计算滚动特征的向量化等价性守护。

sliding_window_view + nanmean/nanstd 替代逐行 Python 循环，必须与原始实现
逐元素一致（含 NaN 窗口），否则官方 gplearn 的 X 特征列会漂移、破坏 GP 结果。
"""
import warnings

import numpy as np
import pytest

from single_asset.gp_gplearn import _rolling_apply


def _loop_reference(a: np.ndarray, kind: str, w: int) -> np.ndarray:
    """优化前的逐行实现（Ref 保留，这里只做 Mean/Std 对照）。"""
    a = a.astype(float)
    out = np.full_like(a, np.nan, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(w - 1, a.shape[0]):
            win = a[i - w + 1:i + 1]
            if kind == "Mean":
                out[i] = np.nanmean(win, axis=0)
            elif kind == "Std":
                out[i] = np.nanstd(win, axis=0)
    return out


@pytest.mark.parametrize("kind", ["Mean", "Std"])
@pytest.mark.parametrize("shape,w", [((300, 1), 5), ((400, 1), 20),
                                      ((300, 8), 10), ((200, 30), 60)])
def test_vectorized_rolling_matches_loop(kind, shape, w):
    rng = np.random.default_rng(42)
    a = rng.normal(size=shape)
    a[rng.random(shape) < 0.05] = np.nan       # 注入 NaN
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = _rolling_apply(a, kind, w)
        ref = _loop_reference(a, kind, w)
    assert np.allclose(got, ref, equal_nan=True, atol=1e-10), f"{kind} shape={shape} w={w}"


def test_rolling_ref_semantics_unchanged():
    """Ref 分支的索引语义保持不变（含原来的边界行为）。"""
    a = np.arange(20, dtype=float).reshape(-1, 1)
    out = _rolling_apply(a, "Ref", 5)
    ref = _loop_reference_ref(a, 5)
    assert np.allclose(out, ref, equal_nan=True)


def _loop_reference_ref(a, w):
    out = np.full_like(a, np.nan, dtype=float)
    for i in range(w - 1, a.shape[0]):
        out[i] = a[i - w]
    return out


def test_rolling_all_nan_window_stays_nan():
    """全 NaN 窗口结果仍为 NaN，不引入 0 或 inf。"""
    a = np.full((50, 2), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = _rolling_apply(a, "Mean", 10)
        s = _rolling_apply(a, "Std", 10)
    assert np.isnan(m).all() and np.isnan(s).all()


def test_rolling_too_short_returns_all_nan():
    a = np.ones((5, 2))
    out = _rolling_apply(a, "Mean", 10)
    assert np.isnan(out).all()
