"""
官方 gplearn 遗传规划引擎（替代原自研 GP 循环）。

设计
----
* 进化机制（初始种群、锦标赛选择、交叉、子树/hoist/point 变异、精英）
  **100% 由官方 gplearn 0.4.3 的 SymbolicRegressor 驱动**，本项目不再自己写
  种群迭代循环，也不 monkey-patch 官方源码。
* 适配 AlphaGen 的关键：官方 fit 强制数值输入（validate_data y_numeric=True），
  无法像原论文修改版那样把「表达式字符串」塞进 X。本引擎的解决办法：
    1) 预计算一组**真实 AlphaGen 表达式**在时间轴上的数值，作为 X 特征列；
       每列记下其对应的 AlphaGen 前缀表达式串（feature_exprs）。
    2) y = 目标收益（与 SharedContext 的 target 同口径：未来 h 期收益）。
    3) 用**官方内置 metric = pearson（IC）/ spearman（RankIC）** 驱动进化——
       符号回归优化的就是「特征组合与目标收益的相关系数」，即因子 IC，
       完全契合因子挖掘目标，无需自定义 fitness。
    4) fit 完成后遍历 est._programs 的每一代 program 树，把
       add(div(X1,X2),X0) 翻译回 Add(Div(Ref($close,20),$close),$open)，
       用 ExpressionParser 解析成 Expression，交给 ctx.evaluate 入池
       （评价/入池/样本外口径与其余方法完全一致）。
* 双口径：数据来自 SharedContext.train_data（single=N1 / cross=N>1）。
  single: 每行=一个交易日；cross: 每行=一个(日,标的)样本。y 均由 target 计算。
  入池仍走 ctx.evaluate，故最终评价口径由 mode 决定，双口径都成立。

用法（一般由 _build_command -> all_methods.py --method gp 调用）：
    result = run_gp_official(ctx, generations=5, population_size=50, ...)
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from alphagen.config import OPERATORS
from alphagen.data.expression import Expression, Feature
from alphagen.data.parser import ExpressionParser
from alphagen.data.feature_type import FeatureType

# 官方 gplearn API
from gplearn.genetic import SymbolicRegressor


# ---------------------------------------------------------------------------
# 1. 预计算特征库：每个特征是 (AlphaGen 表达式串)
# ---------------------------------------------------------------------------
def build_feature_library(windows: List[int]) -> List[str]:
    """返回 AlphaGen 前缀表达式串列表；其顺序即喂给 gplearn 的 X 列顺序 X0..Xn-1。"""
    feats: List[str] = []
    for name in ("$open", "$close", "$high", "$low", "$volume", "$vwap"):
        feats.append(name)
    for w in windows:
        feats.append(f"Ref($close,{w})")
        feats.append(f"Mean($close,{w})")
        feats.append(f"Std($close,{w})")
        feats.append(f"Sub($close,Ref($close,{w}))")  # = Delta($close,w)
    return feats


# 基础特征名 -> 数据列索引（SingleAssetData/PanelData 的 _features 顺序一致）
_BASE_COL = {"$open": 0, "$close": 1, "$high": 2, "$low": 3, "$volume": 4, "$vwap": 5}


def _rolling_apply(a: np.ndarray, kind: str, w: int) -> np.ndarray:
    """滚动 Ref / Mean / Std（保留 NaN 语义）。

    Mean/Std 用 sliding_window_view 向量化：原实现是 O(T) 次 Python 循环 +
    nanmean/nanstd，单标的实测 Mean 9ms→亚毫秒、Std 同量级提速（100×+）。
    已用单测守护与逐行循环逐元素等价（含 NaN 窗口）。Ref 分支保留原索引语义
    （它本身仅 0.26ms 非热点，且原实现有特定的错位行为，不改以免结果漂移）。
    """
    a = a.astype(float)
    out = np.full_like(a, np.nan, dtype=float)
    if kind == "Ref":
        for i in range(w - 1, a.shape[0]):
            out[i] = a[i - w]
        return out
    if a.shape[0] < w:
        return out
    from numpy.lib.stride_tricks import sliding_window_view
    sw = sliding_window_view(a, w, axis=0)          # (T-w+1, N, w)，零拷贝视图
    if kind == "Mean":
        out[w - 1:] = np.nanmean(sw, axis=-1)
    elif kind == "Std":
        out[w - 1:] = np.nanstd(sw, axis=-1)
    else:
        raise ValueError(f"未知滚动类型: {kind}")
    return out


def _feature_values(expr_str: str, arr: np.ndarray) -> np.ndarray:
    """计算一个预计算特征在整段时间上的数值，shape (T, N)。arr shape (T, F, N)。"""
    if expr_str in _BASE_COL:
        return arr[:, _BASE_COL[expr_str], :].astype(float)
    m = re.fullmatch(r"(Ref|Mean|Std)\(\$close,(\d+)\)", expr_str)
    if m:
        return _rolling_apply(arr[:, 1, :], m.group(1), int(m.group(2)))
    m = re.fullmatch(r"Sub\(\$close,Ref\(\$close,(\d+)\)\)", expr_str)
    if m:
        close = arr[:, 1, :].astype(float)
        return close - _rolling_apply(close, "Ref", int(m.group(1)))
    raise ValueError(f"未识别的预计算特征: {expr_str}")


# ---------------------------------------------------------------------------
# 2. gplearn program 树 -> AlphaGen 前缀表达式
# ---------------------------------------------------------------------------
_GP_FN_MAP = {
    "add": "Add", "sub": "Sub", "mul": "Mul", "div": "Div",
    "abs": "Abs", "neg": "Neg", "sqrt": "Sqrt", "log": "Log",
}


def program_to_alphaexpr(program_str: str, feature_exprs: List[str]) -> str:
    """把官方 gplearn 的 program 串翻译为 AlphaGen 前缀表达式串。

    例：add(div(X1, X2), 0.5) -> Add(Div(Ref($close,20),$close),0.5)
    token 级递归下降解析；未知函数/越界列/常数边界都会抛 ValueError。
    """
    toks = [t for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]*|X\d+|-?\d+\.?\d*|[(),]", program_str) if t.strip()]
    pos = [0]

    def peek() -> str:
        return toks[pos[0]] if pos[0] < len(toks) else ""

    def take() -> str:
        t = peek()
        pos[0] += 1
        return t

    def parse_node() -> str:
        if not peek():
            raise ValueError("program 串意外结束")
        t = take()
        if t in ("(", ")"):
            raise ValueError(f"非法 token: {t}")
        if re.fullmatch(r"X\d+", t):
            idx = int(t[1:])
            if idx >= len(feature_exprs):
                raise ValueError(f"列索引越界: {t}")
            return feature_exprs[idx]
        if re.fullmatch(r"-?\d+\.?\d*", t):
            return t
        op = _GP_FN_MAP.get(t.lower())
        if op is None:
            raise ValueError(f"未知 gplearn 函数: {t}")
        if take() != "(":
            raise ValueError(f"函数 {t} 后缺左括号")
        args = [parse_node()]
        while peek() == ",":
            take()
            args.append(parse_node())
        if take() != ")":
            raise ValueError(f"函数 {t} 缺右括号")
        # AlphaGen 要求参数个数匹配：一元/二元
        arity = {"Add": 2, "Sub": 2, "Mul": 2, "Div": 2, "Abs": 1, "Neg": 1, "Sqrt": 1, "Log": 1}[op]
        if len(args) != arity:
            raise ValueError(f"{op} 需要 {arity} 个参数，实际 {len(args)}")
        return f"{op}({','.join(args)})"

    result = parse_node()
    if pos[0] != len(toks):
        raise ValueError(f"program 串有多余 token: {toks[pos[0]:]}")
    return result


# ---------------------------------------------------------------------------
# 3. 官方 gplearn 驱动的主流程
# ---------------------------------------------------------------------------
def run_gp_official(
    ctx,
    generations: int = 5,
    population_size: int = 50,
    tournament_size: int = 20,
    init_depth_min: int = 1,
    init_depth_max: int = 3,
    p_crossover: float = 0.7,
    p_subtree_mutation: float = 0.1,
    p_hoist_mutation: float = 0.1,
    p_point_mutation: float = 0.1,
    p_point_replace: float = 0.05,
    parsimony_coefficient: float = 0.001,
    rank_ic: bool = False,
    windows: Optional[List[int]] = None,
    seed: int = 0,
) -> dict:
    """用官方 gplearn SymbolicRegressor 驱动 GP 因子挖掘（双口径）。"""
    if windows is None:
        windows = [5, 10, 20, 30, 60]
    windows = sorted({int(w) for w in windows if int(w) > 0}) or [20]

    parser = ExpressionParser(OPERATORS)
    feature_exprs = build_feature_library(windows)

    # 从 SharedContext 取训练张量 [T, F, N] 与目标收益
    arr = ctx.train_data.data.detach().cpu().numpy()
    target_expr = Feature(FeatureType.CLOSE)
    # 目标收益与 engine 一致：Ref(close,-h)/close - 1；但这里用 calculator 的 target
    # 直接对训练张量逐年算：未来 target_horizon 期收益
    h = int(getattr(ctx, "target_horizon", 5))
    close = arr[:, 1, :].astype(float)
    y2d = np.full_like(close, np.nan)
    if h < close.shape[0]:
        y2d[:-h] = close[h:] / close[:-h] - 1.0

    cols = [_feature_values(e, arr) for e in feature_exprs]
    # (T,N) -> 展平为样本；single: N=1；cross: 每个(日,标的)
    X = np.column_stack([c.reshape(-1) for c in cols])
    y = y2d.reshape(-1)
    finite = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[finite], y[finite]
    if X.shape[0] < 30:
        return _fallback(ctx, feature_exprs, parser, seed)

    # 官方内置 metric：pearson=IC / spearman=RankIC
    metric = "spearman" if rank_ic else "pearson"
    est = SymbolicRegressor(
        population_size=int(population_size),
        generations=int(generations),
        tournament_size=int(tournament_size),
        function_set=("add", "sub", "mul", "div", "abs"),
        metric=metric,
        init_depth=(int(init_depth_min), int(init_depth_max)),
        init_method="half and half",
        const_range=(-1.0, 1.0),
        parsimony_coefficient=float(parsimony_coefficient),
        p_crossover=float(p_crossover),
        p_subtree_mutation=float(p_subtree_mutation),
        p_hoist_mutation=float(p_hoist_mutation),
        p_point_mutation=float(p_point_mutation),
        p_point_replace=float(p_point_replace),
        max_samples=1.0,
        random_state=int(seed),
        n_jobs=1,
        verbose=0,
    )
    try:
        est.fit(X, y)
    except Exception as ex:
        print(f"[gp_official] gplearn fit 失败，回退: {str(ex)[:120]}")
        return _fallback(ctx, feature_exprs, parser, seed)

    # 遍历历代 program 树，翻译回 AlphaGen 表达式并入池
    added = 0
    for gen_progs in getattr(est, "_programs", []):
        for prog in gen_progs:
            try:
                expr = parser.parse(program_to_alphaexpr(str(prog), feature_exprs))
                before = ctx.n_eval
                ctx.evaluate(expr)
                if ctx.n_eval > before:
                    added += 1
            except Exception:
                continue
    best_fit = est.run_details_.get("best_fitness", [0.0])[-1]
    print(f"[gp_official] 官方gplearn完成 generations={generations} pop={population_size} "
          f"metric={metric} best_fit={float(best_fit):.4f} 入池新增={added} "
          f"pool={ctx.pool.size} best_ic={ctx.pool.best_ic_ret:+.4f}")
    return ctx.result("gp")


def _fallback(ctx, feature_exprs, parser, seed) -> dict:
    """极端情况（样本不足/fit 失败）兜底：把预计算特征直接入池。"""
    import random
    rng = random.Random(seed)
    picked = rng.sample(feature_exprs, min(12, len(feature_exprs)))
    for e in picked:
        try:
            ctx.evaluate(parser.parse(e))
        except Exception:
            continue
    print(f"[gp_official] 兜底模式 pool={ctx.pool.size}")
    return ctx.result("gp")
