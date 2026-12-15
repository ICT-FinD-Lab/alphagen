"""
统一的「信号 → 仓位 → 净值 → 风险收益指标」纯函数。

为什么需要它
------------
此前只有回测接口 (/api/backtest/run) 内联算过 total_return / max_drawdown，
各方法训练产物（RL/GP/LLM pool.json、LGBM 结果）落盘的只有 IC 系列，
唯独 Naive 基线有完整收益/回撤。结果就是方法对比时「只有 IC 可比」。

本模块把回测页那套口径抽成无副作用纯函数，供：
  1. 各方法训练结束时，用样本外组合信号真实计算并落盘收益/回撤；
  2. 回测接口复用，保证「落盘指标」与「回测页指标」口径完全一致。

口径（与回测页严格一致）
------------------------
signal → 全样本 z-score → 截断 [-z_clip,z_clip] → tanh 映射为仓位；
ret 为样本外逐日收益（target = close[t+h]/close[t]-1）；
strat_ret = pos*ret - turnover*(open_cost+close_cost)；
equity = cumprod(1+strat_ret)；指标由 equity/strat_ret 导出。

横截面口径下（挖掘池组合信号、LGBM 横截面 pred/y）signal/ret 为 [T,N]，
与单标的统一走 reshape(-1) 拍平成一条样本序列后套用同一套公式；这是一致性
优先的简化口径（不逐标的建组合），落盘指标用于横向对比而非精确交易复盘。
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


DEFAULT_TRADING_PARAMS = {
    "z_clip": 3.0,
    "open_cost": 0.0015,
    "close_cost": 0.0015,
    "ann": 252,
}


def signal_to_metrics(
    signal: Sequence[float],
    ret: Sequence[float],
    z_clip: float = 3.0,
    open_cost: float = 0.0015,
    close_cost: float = 0.0015,
    ann: int = 252,
) -> Dict[str, float]:
    """由信号与收益序列算净值风险收益指标；无 NaN/Inf 泄漏、无复数年化。

    这就是回测页 1151-1184 行口径的纯函数版本，两者应保持一致。
    """
    sig = np.asarray(signal, dtype=float).reshape(-1)
    r = np.asarray(ret, dtype=float).reshape(-1)
    n = min(len(sig), len(r))
    sig, r = sig[:n], r[:n]
    if n == 0:
        return {k: 0.0 for k in ("sharpe", "annual_return", "total_return", "max_drawdown", "win_rate")}

    s = (sig - np.nanmean(sig)) / (np.nanstd(sig) + 1e-9)
    pos = np.nan_to_num(np.tanh(np.clip(s, -z_clip, z_clip)))
    r = np.nan_to_num(r)
    turnover = np.abs(np.diff(np.concatenate([[0], pos])))
    cost = turnover * (open_cost + close_cost)
    strat_ret = pos * r - cost

    equity = np.cumprod(1 + strat_ret)
    sharpe = float(np.mean(strat_ret) / (np.std(strat_ret) + 1e-9) * ann ** 0.5)
    total_return = float(equity[-1] - 1)
    final_equity = max(float(equity[-1]), 0.0)  # 负数小数幂会产生复数，钳到 0
    annual_return = float(final_equity ** (ann / max(n, 1)) - 1)
    drawdown = equity / np.maximum.accumulate(equity) - 1
    max_dd = float(drawdown.min())
    return {
        "sharpe": round(sharpe, 4),
        "annual_return": round(annual_return, 6),
        "total_return": round(total_return, 6),
        "max_drawdown": round(max_dd, 6),
        "win_rate": round(float((strat_ret > 0).mean()), 6),
    }


def pool_backtest_metrics(pool, calc_test, trading_params: dict | None = None) -> Dict[str, float]:
    """用因子池在样本外计算器上的组合信号与目标收益算真实净值指标。

    pool 需提供 .exprs / .size / .weights；calc_test 需提供
    .make_ensemble_alpha(exprs, weights) 与 .target（均为 Tensor）。
    size==0 或任意异常都返回全 0，绝不因落盘指标失败而中断训练。
    """
    p = {**DEFAULT_TRADING_PARAMS, **(trading_params or {})}
    try:
        if pool.size == 0:
            return {k: 0.0 for k in ("sharpe", "annual_return", "total_return", "max_drawdown", "win_rate")}
        import torch

        with torch.no_grad():
            signal = calc_test.make_ensemble_alpha(pool.exprs[:pool.size], pool.weights)
            ret = calc_test.target
        return signal_to_metrics(
            signal.detach().cpu().numpy(),
            ret.detach().cpu().numpy(),
            z_clip=float(p["z_clip"]),
            open_cost=float(p["open_cost"]),
            close_cost=float(p["close_cost"]),
            ann=int(p["ann"]),
        )
    except Exception:
        return {k: 0.0 for k in ("sharpe", "annual_return", "total_return", "max_drawdown", "win_rate")}
