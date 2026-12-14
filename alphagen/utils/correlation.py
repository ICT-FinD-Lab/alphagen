"""
IC / RankIC 批量计算。

本模块把「秩次计算」交给 scipy 官方实现（scipy.stats.rankdata），只对批量
Pearson 公式保留向量化的 torch 实现（scipy.stats.pearsonr 仅支持单对向量、
且不支持 GPU 与 NaN 掩码，无法直接用于 [days, stocks] 的逐日批量 IC）。

    - 秩次：scipy.stats.rankdata(method="average") —— 官方并列平均秩。
      官方秩从 1 起、原自研秩从 0 起；整体平移不改变 Pearson，这里减 1
      保持与原实现逐元素一致（含单测守护）。
    - Pearson：协方差 / 标准差的向量化公式，与 scipy.stats.pearsonr 数学等价。
"""
import numpy as np
import torch
from torch import Tensor
from scipy.stats import rankdata as _scipy_rankdata

from alphagen.utils.pytorch_utils import masked_mean_std


def _mask_either_nan(x: Tensor, y: Tensor, fill_with: float = torch.nan):
    x = x.clone()                       # [days, stocks]
    y = y.clone()                       # [days, stocks]
    nan_mask = x.isnan() | y.isnan()
    x[nan_mask] = fill_with
    y[nan_mask] = fill_with
    n = (~nan_mask).sum(dim=1)
    return x, y, n, nan_mask


def _rank_data_1d(x: Tensor) -> Tensor:
    """单行秩次：scipy 官方并列平均秩，平移到从 0 起（与原实现等价）。

    scipy 1.17 起 rankdata 遇到任何 NaN 会令整行返回 NaN，因此对 NaN
    先替换为 +inf（排到末尾），排完后再把原 NaN 位置还原为 NaN，
    由上层 _rank_data 统一清零——保证非 NaN 元素的秩次不受影响。
    """
    arr = x.detach().cpu().numpy()
    nan_pos = np.isnan(arr)
    work = np.where(nan_pos, np.inf, arr)
    ranks = _scipy_rankdata(work, method="average") - 1.0   # scipy 1-based -> 0-based
    ranks = np.where(nan_pos, np.nan, ranks)
    return torch.as_tensor(ranks, dtype=x.dtype, device=x.device)


def _rank_data(x: Tensor, nan_mask: Tensor) -> Tensor:
    rank = torch.stack([_rank_data_1d(row) for row in x])
    rank[nan_mask] = 0
    return rank  # [d, s]


def _batch_pearsonr_given_mask(
    x: Tensor, y: Tensor,
    n: Tensor, mask: Tensor
) -> Tensor:
    x_mean, x_std = masked_mean_std(x, n, mask)
    y_mean, y_std = masked_mean_std(y, n, mask)
    cov = (x * y).sum(dim=1) / n - x_mean * y_mean
    stdmul = x_std * y_std
    stdmul[(x_std < 1e-3) | (y_std < 1e-3)] = 1
    corrs = cov / stdmul
    return corrs


def batch_spearmanr(x: Tensor, y: Tensor) -> Tensor:
    x, y, n, nan_mask = _mask_either_nan(x, y)
    rx = _rank_data(x, nan_mask)
    ry = _rank_data(y, nan_mask)
    return _batch_pearsonr_given_mask(rx, ry, n, nan_mask)


def batch_pearsonr(x: Tensor, y: Tensor) -> Tensor:
    return _batch_pearsonr_given_mask(*_mask_either_nan(x, y, fill_with=0.))
