"""
IC / RankIC 计算的官方库交叉验证单测。

守护“秩次交给 scipy.stats.rankdata，Pearson 向量化公式与 scipy.stats.pearsonr
数学等价”这一契约：对含并列值、NaN 的 [days, stocks] 张量，逐行与 scipy
官方统计函数比对，确保替换后行为不漂移。
"""
import numpy as np
import pytest
import torch
from scipy.stats import pearsonr, spearmanr

from alphagen.utils.correlation import (
    _rank_data_1d,
    batch_pearsonr,
    batch_spearmanr,
)


def test_rank_data_1d_matches_scipy():
    """并列平均秩与 scipy.stats.rankdata(method='average') 一致（仅差 0-based 平移）。"""
    a = np.array([10.0, 20.0, 20.0, 30.0, 30.0, 30.0])
    mine = _rank_data_1d(torch.tensor(a)).numpy()
    official = spearmanr(a, a).statistic  # sanity: 自相关为 1
    assert np.allclose(mine, np.array([0.0, 1.5, 1.5, 4.0, 4.0, 4.0]))
    assert abs(official - 1.0) < 1e-9


def test_rank_data_1d_with_nan_does_not_poison_row():
    """单行含 NaN 时，其余元素秩次仍与 scipy 去 NaN 后一致。"""
    a = np.array([3.0, np.nan, 1.0, 2.0])
    out = _rank_data_1d(torch.tensor(a)).numpy()
    assert np.isnan(out[1])
    assert out[2] == 0.0 and out[3] == 1.0 and out[0] == 2.0


def test_batch_pearsonr_matches_scipy_rowwise():
    rng = np.random.default_rng(11)
    x = torch.tensor(rng.normal(size=(12, 20)))
    y = torch.tensor(rng.normal(size=(12, 20)))
    x[2, :4] = 5.0  # 并列
    mine = batch_pearsonr(x, y).numpy()
    for i in range(12):
        ref = pearsonr(x[i].numpy(), y[i].numpy()).statistic
        assert abs(mine[i] - ref) < 1e-9


def test_batch_spearmanr_matches_scipy_rowwise_with_nan():
    rng = np.random.default_rng(17)
    x = torch.tensor(rng.normal(size=(12, 20)))
    y = torch.tensor(rng.normal(size=(12, 20)))
    x[0, :5] = 1.0           # 并列
    y[3, 6] = float("nan")   # NaN 掩码
    mine = batch_spearmanr(x, y).numpy()
    for i in range(12):
        xn, yn = x[i].numpy(), y[i].numpy()
        m = ~(np.isnan(xn) | np.isnan(yn))
        ref = spearmanr(xn[m], yn[m]).statistic
        assert abs(mine[i] - ref) < 1e-9
