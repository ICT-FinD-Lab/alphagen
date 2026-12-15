"""回测执行轨迹（trace）工具：分阶段打点 + 关键中间量快照。

解决"回测完全是黑盒、中间过程不可见"的痛点：
  - StageTracer：记录每个阶段的累积耗时与相对上一步耗时（毫秒）；
  - snapshot：把信号/仓位/成本/指标的摘要转成可 JSON 化的 dict。
纯函数 + 类，无 FastAPI 依赖，便于单测。
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np


class StageTracer:
    """轻量阶段计时器：mark(stage, detail) 追加一条轨迹。"""

    def __init__(self) -> None:
        self._t0 = time.perf_counter()
        self._prev = self._t0
        self.events: List[Dict[str, Any]] = []

    def mark(self, stage: str, detail: str = "") -> Dict[str, Any]:
        now = time.perf_counter()
        ev = {
            "stage": stage,
            "ms": round((now - self._t0) * 1000, 3),          # 距开始累计毫秒
            "step_ms": round((now - self._prev) * 1000, 3),   # 距上一步毫秒
            "detail": str(detail),
        }
        self.events.append(ev)
        self._prev = now
        return ev

    def dump(self) -> List[Dict[str, Any]]:
        return list(self.events)


def _stat(arr) -> Optional[Dict[str, float]]:
    """把一维数组摘要成 min/max/mean/std，含 NaN 保护；None 输入返回 None。"""
    a = np.asarray(arr, dtype=float).reshape(-1)
    finite = a[np.isfinite(a)]
    if finite.size == 0:
        return None
    return {
        "min": round(float(finite.min()), 6),
        "max": round(float(finite.max()), 6),
        "mean": round(float(finite.mean()), 6),
        "std": round(float(finite.std()), 6),
        "n_finite": int(finite.size),
        "n_total": int(a.size),
    }


def _amount(x: Any, nd: int = 6) -> Optional[float]:
    try:
        return round(float(x), nd)
    except (TypeError, ValueError):
        return None


def make_trace(*, expression: str, n_days: int, signal: Any, pos: Any,
               turnover: Any, cost: Any, strat_ret: Any, metrics: Dict[str, Any],
               z_clip: float, open_cost: float, close_cost: float,
               ann: int, events: List[Dict[str, Any]]) -> Dict[str, Any]:
    """汇总回测关键中间量为可 JSON 化 trace。"""
    return {
        "expression": expression,
        "n_days": n_days,
        "params": {
            "z_clip": z_clip, "open_cost": open_cost,
            "close_cost": close_cost, "ann": ann,
        },
        "signal": _stat(signal),
        "position": _stat(pos),
        "turnover": {
            "mean": _amount(np.mean(turnover)),
            "sum": _amount(np.sum(turnover)),
        },
        "cost": {"mean": _amount(np.mean(cost), 8),
                 "sum": _amount(np.sum(cost), 6)},
        "strategy_return": _stat(strat_ret),
        "metrics": {k: _amount(v) for k, v in metrics.items()},
        "events": events,
    }
