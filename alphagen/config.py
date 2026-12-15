"""
AlphaGen 全局配置。

所有变量都支持环境变量覆盖（AG_*），默认值与原项目完全一致：
  - 前端 Settings 页保存 -> 训练子进程注入 AG_* 环境变量 -> 此处读取生效
  - 未设置环境变量时退化为原硬编码默认值，保证向后兼容
"""
import os
from typing import Type
from alphagen.data.expression import *


def _get_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _get_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _get_int_list(name: str, default):
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return list(default)
    try:
        return [int(x.strip()) for x in raw.split(",") if x.strip()]
    except (TypeError, ValueError):
        return list(default)


def _get_float_list(name: str, default):
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return list(default)
    try:
        return [float(x.strip()) for x in raw.split(",") if x.strip()]
    except (TypeError, ValueError):
        return list(default)


MAX_EXPR_LENGTH = _get_int("AG_MAX_EXPR_LENGTH", 15)
MAX_EPISODE_LENGTH = _get_int("AG_MAX_EPISODE_LENGTH", 256)

_DEFAULT_OPERATORS: List[Type[Operator]] = [
    # Unary（本轮启用：Sign/CSRank + 新增 Sqrt/Inverse/Sin/Cos）
    Abs, Sign, Log, Sqrt, Inverse, Sin, Cos, CSRank,
    # Binary（本轮启用：Pow + 新增 Mod）
    Add, Sub, Mul, Div, Pow, Mod, Greater, Less,
    # Rolling（本轮启用：Skew/Kurt/Rank + 新增 ArgMax/ArgMin）
    Ref, Mean, Sum, Std, Var, Skew, Kurt,
    Max, Min, Med, Mad, Rank, ArgMax, ArgMin, Delta, WMA, EMA,
    # Pair rolling（本轮新增 Beta）
    Cov, Corr, Beta,
    # Alpha158 缺口：单输入滚动（隐式时间轴/分位/排名/极值位置）
    Slope, Rsquare, Resi, Quantile20, Quantile80, TSRank, IdxMax, IdxMin,
]
# 算子名 -> 类 的映射，用于按环境变量 AG_OPERATORS 构造算子集合
# 与 expression.Operators 全集保持逐项一致，保证前端可勾选任一算子。
_OPERATOR_BY_NAME = {cls.__name__: cls for cls in [
    Abs, Sign, Log, Sqrt, Inverse, Sin, Cos, CSRank,
    Add, Sub, Mul, Div, Pow, Mod, Greater, Less,
    Ref, Mean, Sum, Std, Var, Skew, Kurt, Max, Min, Med, Mad, Rank,
    ArgMax, ArgMin, Delta, WMA, EMA,
    Cov, Corr, Beta,
    Slope, Rsquare, Resi, Quantile20, Quantile80, TSRank, IdxMax, IdxMin,
]}


def _build_operators():
    raw = os.environ.get("AG_OPERATORS")
    if not raw or not raw.strip():
        return list(_DEFAULT_OPERATORS)
    names = [n.strip() for n in raw.split(",") if n.strip()]
    ops = [_OPERATOR_BY_NAME[n] for n in names if n in _OPERATOR_BY_NAME]
    return ops if ops else list(_DEFAULT_OPERATORS)


OPERATORS: List[Type[Operator]] = _build_operators()

DELTA_TIMES = _get_int_list("AG_DELTA_TIMES", [1, 5, 10, 20, 40])

CONSTANTS = _get_float_list(
    "AG_CONSTANTS",
    [-30., -10., -5., -2., -1., -0.5, 0.0, 1e-12, 0.01, 0.5, 1., 2., 5., 10., 30.],
)

REWARD_PER_STEP = _get_float("AG_REWARD_PER_STEP", 0.)
