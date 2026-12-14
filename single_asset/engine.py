"""
单标的统一搜索引擎。

把 5 种挖掘方法统一到同一套基础设施上：
    数据(single_asset.data) + 时序IC计算器(single_asset.calculator) + 因子池(linear_alpha_pool)

每种方法的差别只在「如何生成候选表达式」，评价与入池完全一致：
    single_asset_rl : MaskablePPO 交互式构造（仍走 single_asset.train，最优化）
    rl_harla        : RL 探索 + 周期性 LLM/HARLA 风格改因子
    llm_only        : 纯 LLM 风格迭代生成/改写候选（无 API key 时用内置启发式生成器）
    gp              : 遗传规划（种群 + 锦标赛选择 + 交叉 + 变异）
    dso             : 深度符号回归（优先队列贪心/束搜索式符号构建）

本模块提供：
    SharedContext —— 数据/计算器/因子池的统一装配
    random_expression —— 从 config 的算子/时间窗/常数构造合法表达式树
    CandidatePool —— 候选去重 + 适应度缓存
"""
from __future__ import annotations

import random
from typing import Tuple

import numpy as np
import torch

from alphagen.config import OPERATORS, DELTA_TIMES, CONSTANTS
from alphagen.data.expression import (
    Expression, Feature, Constant, DeltaTime, Ref,
    UnaryOperator, BinaryOperator, RollingOperator, PairRollingOperator,
)
from alphagen.models.linear_alpha_pool import MseAlphaPool, MeanStdAlphaPool
from alphagen_qlib.stock_data import FeatureType

from single_asset.data import load_data
from single_asset.calculator import TimeSeriesAlphaCalculator, CrossSectionAlphaCalculator
from single_asset.panel_data import load_panel


FEATURE_TYPES = list(FeatureType)


# ---------------------------------------------------------------------------
# 算子按元数分类（用于随机构造合法的表达式树）
# ---------------------------------------------------------------------------
def _classify_operators():
    unary, binary, rolling, pair_rolling = [], [], [], []
    for op in OPERATORS:
        if issubclass(op, PairRollingOperator):
            pair_rolling.append(op)
        elif issubclass(op, RollingOperator):
            rolling.append(op)
        elif issubclass(op, BinaryOperator):
            binary.append(op)
        elif issubclass(op, UnaryOperator):
            unary.append(op)
    return unary, binary, rolling, pair_rolling


UNARY_OPS, BINARY_OPS, ROLLING_OPS, PAIR_ROLLING_OPS = _classify_operators()


# ---------------------------------------------------------------------------
# 共享上下文：数据 + 计算器 + 因子池
# ---------------------------------------------------------------------------
class SharedContext:
    """所有方法共用的一份运行时上下文。"""

    def __init__(
        self,
        data: str,
        target_horizon: int = 5,
        pool_capacity: int = 10,
        pool_type: str = "mse",
        l1_alpha: float = 5e-3,
        ic_lower_bound: float = 0.0,
        max_backtrack_days: int = 60,
        device: str = "cpu",
        seed: int = 0,
        train_end: str = "",
        oos_start: str = "",
        rank_ic: bool = False,
        mode: str = "single",
        min_stocks: int = 5,
    ):
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.device = torch.device(device)
        self.target_horizon = target_horizon
        self.mode = "cross" if str(mode).lower() == "cross" else "single"

        max_future = max(30, target_horizon + 5)
        # ★ 双口径装配：single=N=1 时序；cross=N>1 横截面（表达式引擎原生支持 [T,F,N]）
        if self.mode == "cross":
            data_all = load_panel(
                data, max_backtrack_days=max_backtrack_days,
                max_future_days=max_future, device=self.device,
            )
        else:
            data_all = load_data(
                data, max_backtrack_days=max_backtrack_days,
                max_future_days=max_future, device=self.device,
            )
        dates = data_all.dates

        def subset(d0, d1):
            s = int(dates.searchsorted(d0)) if d0 else 0
            e = int(dates.searchsorted(d1)) if d1 else data_all.n_days
            return data_all[s:e]

        # 兼容空日期串；越界时退回全量 80/20 切分
        try:
            tr = subset(train_end or None, oos_start or None) if (train_end or oos_start) else data_all
            if tr.n_days < 20:
                cut = int(data_all.n_days * 0.8)
                tr, te = data_all[:cut], data_all[cut:]
            else:
                te = subset(oos_start or None, None)
                if te.n_days < 5:
                    cut = int(data_all.n_days * 0.8)
                    tr, te = data_all[:cut], data_all[cut:]
        except Exception:
            cut = int(data_all.n_days * 0.8)
            tr, te = data_all[:cut], data_all[cut:]

        self.train_data, self.test_data = tr, te
        n_stocks = data_all.n_stocks
        print(f"[engine] mode={self.mode} · 标的数={n_stocks} · 训练 {tr.n_days} 天 / 样本外 {te.n_days} 天")

        close = Feature(FeatureType.CLOSE)
        target = Ref(close, -target_horizon) / close - 1.0
        # ★ 同一 target 表达式，两种口径用各自计算器；因子池/搜索/RL 完全复用
        if self.mode == "cross":
            calc_cls = lambda d: CrossSectionAlphaCalculator(
                d, target=target, rank_ic=rank_ic, min_stocks=min_stocks
            )
        else:
            calc_cls = lambda d: TimeSeriesAlphaCalculator(d, target=target, rank_ic=rank_ic)
        self.calc_train = calc_cls(tr)
        self.calc_test = calc_cls(te)

        pool_cls = {"mse": MseAlphaPool, "mean_std": MeanStdAlphaPool}.get(
            str(pool_type).lower().replace("-", "_"), MseAlphaPool
        )
        self.pool = pool_cls(
            capacity=pool_capacity,
            calculator=self.calc_train,
            ic_lower_bound=(ic_lower_bound if ic_lower_bound > 0 else None),
            l1_alpha=l1_alpha,
            device=self.device,
        )
        self.pool_capacity = pool_capacity
        self.n_eval = 0
        self._seen = set()

    def evaluate(self, expr: Expression) -> float:
        """评价一个候选并尝试入池，返回组合目标值（适应度）。异常候选返回 0。"""
        key = str(expr)
        if key in self._seen:
            return self.pool.best_obj
        self._seen.add(key)
        self.n_eval += 1
        try:
            return float(self.pool.try_new_expr(expr))
        except Exception:
            return 0.0

    def single_ic(self, expr: Expression) -> float:
        """单因子时序 IC（用于候选排序，不受池容量限制）。"""
        try:
            return float(self.calc_train.calc_single_IC_ret(expr))
        except Exception:
            return 0.0

    def test_ic(self) -> Tuple[float, float]:
        if self.pool.size == 0:
            return 0.0, 0.0
        try:
            return self.pool.test_ensemble(self.calc_test)
        except Exception:
            return 0.0, 0.0

    def result(self, method: str) -> dict:
        ic, ric = self.test_ic()
        return {
            "method": method,
            "mode": self.mode,
            "n_stocks": int(self.train_data.n_stocks),
            "n_eval": self.n_eval,
            "pool_size": self.pool.size,
            "best_ic_ret": round(float(self.pool.best_ic_ret), 6),
            "oos_ic": round(float(ic), 6),
            "oos_rank_ic": round(float(ric), 6),
            "exprs": self.pool.to_json_dict(),
        }


# ---------------------------------------------------------------------------
# 随机表达式生成：从 config 的算子/时间窗/常数构造合法表达式树
# ---------------------------------------------------------------------------
def random_expression(rng: random.Random, max_depth: int = 3, p_leaf: float = 0.3) -> Expression:
    """递归构造一棵随机表达式树，叶子是特征或常数。"""
    if max_depth <= 0 or rng.random() < p_leaf:
        if rng.random() < 0.8 or not CONSTANTS:
            return Feature(rng.choice(FEATURE_TYPES))
        return Constant(rng.choice(CONSTANTS))

    kind = rng.random()
    try:
        if kind < 0.20 and UNARY_OPS:
            return rng.choice(UNARY_OPS)(random_expression(rng, max_depth - 1, p_leaf))
        if kind < 0.50 and BINARY_OPS:
            return rng.choice(BINARY_OPS)(
                random_expression(rng, max_depth - 1, p_leaf),
                random_expression(rng, max_depth - 1, p_leaf),
            )
        if kind < 0.80 and ROLLING_OPS:
            return rng.choice(ROLLING_OPS)(
                random_expression(rng, max_depth - 1, p_leaf),
                DeltaTime(rng.choice(DELTA_TIMES)),
            )
        if PAIR_ROLLING_OPS:
            return rng.choice(PAIR_ROLLING_OPS)(
                random_expression(rng, max_depth - 1, p_leaf),
                random_expression(rng, max_depth - 1, p_leaf),
                DeltaTime(rng.choice(DELTA_TIMES)),
            )
    except Exception:
        pass
    return Feature(rng.choice(FEATURE_TYPES))


def mutate_expression(expr: Expression, rng: random.Random, max_depth: int = 2) -> Expression:
    """对表达式树做一次变异：替换一个子树 / 包裹一个新算子。

    通过重建子树实现，不依赖表达式内部可变结构。
    """
    # 简单可靠的做法：以一定概率整体包裹一元算子，否则重新随机生成
    r = rng.random()
    try:
        if r < 0.4 and UNARY_OPS:
            return rng.choice(UNARY_OPS)(expr)
        if r < 0.7 and BINARY_OPS:
            op = rng.choice(BINARY_OPS)
            other = random_expression(rng, max_depth, 0.4)
            return op(expr, other) if rng.random() < 0.5 else op(other, expr)
        return random_expression(rng, max_depth + 1, 0.3)
    except Exception:
        return expr


def crossover_expression(a: Expression, b: Expression, rng: random.Random) -> Expression:
    """两点交叉：用二元/滚动算子把两个父代组合，或直接交换子树（用包裹近似）。"""
    try:
        if BINARY_OPS and rng.random() < 0.6:
            return rng.choice(BINARY_OPS)(a, b)
        if ROLLING_OPS:
            # 以 a 为主体，套一层滚动算子，把 b 作为候选分支的概率偏低
            return a if rng.random() < 0.5 else rng.choice(ROLLING_OPS)(a, DeltaTime(rng.choice(DELTA_TIMES)))
    except Exception:
        pass
    return a if rng.random() < 0.5 else b
