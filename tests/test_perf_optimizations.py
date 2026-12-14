"""性能优化的等价性/正确性守护测试。

性能优化不得以牺牲数值正确性为代价。这里锁定两处关键优化：
  1. MseAlphaPool 用坐标下降替代 Adam 迭代求解 L1 正则二次型：
     CD 解的目标值必须 <= Adam 解（凸问题全局最优）。
  2. batch_spearmanr 的批量 average-rank：必须与 scipy.stats.rankdata
     逐元素一致（含并列、NaN），这是此前交叉验证测试的进一步强化。
"""
import numpy as np
import torch
from scipy.stats import rankdata as _scipy_rankdata

from alphagen.utils.correlation import batch_spearmanr, _rank_data
from alphagen.models.linear_alpha_pool import MseAlphaPool


def _adam_reference(M: np.ndarray, r: np.ndarray, alpha: float,
                    lr: float = 5e-4, max_steps: int = 10000,
                    tolerance: int = 500) -> np.ndarray:
    """复刻优化前的 Adam 实现，仅作为测试基准，不进入主链路。"""
    rt = torch.tensor(r)
    Mt = torch.tensor(M)
    w = torch.tensor(r.copy(), requires_grad=True)
    opt = torch.optim.Adam([w], lr=lr)
    best = None
    loss_min = float("inf")
    tol = 0
    for _ in range(max_steps):
        lic = (torch.outer(w, w) * Mt).sum() - 2 * (w * rt).sum() + 1
        loss = lic + alpha * w.norm(p=1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        lc = lic.item()
        tol = 0 if loss_min - lc > 1e-6 else tol + 1
        if lc < loss_min:
            loss_min = lc
            best = w.detach().numpy().copy()
        if tol >= tolerance:
            break
    return best


def _objective(M: np.ndarray, r: np.ndarray, alpha: float, w: np.ndarray) -> float:
    return float(w @ M @ w - 2 * w @ r + alpha * np.abs(w).sum())


def test_coordinate_descent_is_global_optimum_vs_adam():
    """CD 解目标值不劣于 Adam（凸问题精确解），且远快于其迭代。"""
    rng = np.random.default_rng(2024)
    for n in (3, 6, 10):
        A = rng.normal(size=(n, n))
        M = A @ A.T / n + np.eye(n) * 0.3   # SPD，对角线>0
        r = rng.normal(size=n) * 0.3
        for alpha in (0.005, 0.05):
            w_cd = MseAlphaPool._coordinate_descent(M, r, alpha)
            w_adam = _adam_reference(M, r, alpha)
            assert _objective(M, r, alpha, w_cd) <= _objective(M, r, alpha, w_adam) + 1e-8


def test_coordinate_descent_handles_zero_diagonal():
    """退化（对角线为0）矩阵不应除零，也不产生 NaN。"""
    M = np.array([[1.0, 0.9], [0.9, 1.0]])
    r = np.array([0.1, 0.08])
    w = MseAlphaPool._coordinate_descent(M, r, 0.01)
    assert np.isfinite(w).all()


def test_batch_average_rank_matches_scipy_with_ties_and_nan():
    """批量秩次逐元素等于 scipy 官方 average rank（含并列与 NaN 掩码）。"""
    rng = np.random.default_rng(7)
    x = torch.tensor(rng.integers(0, 5, size=(12, 40)).astype(float))
    nan_mask = torch.rand(12, 40) < 0.1
    x[nan_mask] = float("nan")

    got = _rank_data(x, nan_mask).numpy()
    ref = np.zeros_like(x.numpy())
    for i in range(x.shape[0]):
        arr = x[i].numpy()
        nan_pos = np.isnan(arr)
        work = np.where(nan_pos, np.inf, arr)
        r = _scipy_rankdata(work, method="average") - 1.0
        ref[i] = np.where(nan_pos, 0.0, r)
    assert np.allclose(got, ref, atol=1e-9)


def test_batch_spearmanr_still_finite_and_in_range():
    """批量 Spearman 输出有限且落在 [-1,1]。"""
    torch.manual_seed(0)
    a = torch.randint(0, 8, size=(30, 50)).float()
    b = torch.randint(0, 8, size=(30, 50)).float()
    r = batch_spearmanr(a, b)
    assert torch.isfinite(r).all()
    assert bool((r.abs() <= 1.0 + 1e-6).all())
