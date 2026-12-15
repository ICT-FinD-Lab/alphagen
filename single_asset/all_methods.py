"""
统一单标的/横截面因子挖掘入口（精简版）。

本项目只保留 4 种挖掘算法：
    RL                : MaskablePPO 交互式构造（single_asset.train，最优化路径）
    GP                : 官方 gplearn SymbolicRegressor 符号回归（本文件 --method gp）
    LLM               : LLM 迭代生成/改写（本文件 --method llm，无 key 用内置启发式）
    Alpha158+LightGBM : 强监督基线（single_asset.alpha158_lgbm）

本文件承载其中 GP 与 LLM 两种（RL / Alpha158+LGBM 各有独立入口）。
四者共用一套数据/IC/因子池基础设施：SharedContext.evaluate() -> pool.try_new_expr()。
每种都支持 single=单标的时序IC / cross=横截面面板IC 双口径。

用法：
    python -m single_asset.all_methods --method gp  --data demo.csv --steps 2000
    python -m single_asset.all_methods --method llm --data demo.csv --steps 2000
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import List

from single_asset.engine import SharedContext, random_expression, mutate_expression
from alphagen.utils.mining_log import MiningLogger


# ---------------------------------------------------------------------------
# GP：官方 gplearn（替代原自研种群/选择/交叉/变异循环）
# ---------------------------------------------------------------------------
def run_gp(ctx: SharedContext, steps: int, population_size: int,
           init_depth_min: int, init_depth_max: int,
           p_crossover: float, p_subtree_mutation: float,
           tournament_size: int, p_hoist_mutation: float,
           p_point_mutation: float, p_point_replace: float,
           parsimony_coefficient: float, feature_windows: str,
           rank_ic: bool, seed: int) -> dict:
    """用官方 gplearn 驱动 GP；steps 按「代数×种群」换算为 generations。"""
    from single_asset.gp_gplearn import run_gp_official

    windows = [int(x) for x in str(feature_windows).replace(";", ",").split(",") if x.strip()]
    population_size = max(4, int(population_size))
    generations = max(1, int(steps) // population_size)
    mlog = MiningLogger(stage="gp")
    mlog.info(f"官方gplearn: steps={steps} -> generations={generations} "
              f"× pop={population_size}, windows={windows}", stage="gp")
    return run_gp_official(
        ctx,
        generations=generations,
        population_size=population_size,
        tournament_size=tournament_size,
        init_depth_min=init_depth_min,
        init_depth_max=init_depth_max,
        p_crossover=p_crossover,
        p_subtree_mutation=p_subtree_mutation,
        p_hoist_mutation=p_hoist_mutation,
        p_point_mutation=p_point_mutation,
        p_point_replace=p_point_replace,
        parsimony_coefficient=parsimony_coefficient,
        rank_ic=rank_ic,
        windows=windows or None,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# LLM：纯 LLM 迭代（OpenAI 兼容接口优先，否则内置启发式提案器）
# ---------------------------------------------------------------------------
_LLM_SYSTEM = (
    "You are a quantitative alpha factor researcher. "
    "Propose ONE new alpha expression in AlphaGen prefix functional syntax, "
    "using operators like Ref, Mean, Std, Delta, Corr and features $open/$close/$high/$low/$volume/$vwap. "
    "Example: Sub(Div(Ref($close,20),$close),1). Reply with ONLY the expression string."
)


def _llm_propose_via_api(pool_exprs: List[str], api_base: str, api_key: str, model: str) -> str:
    """用 OpenAI 官方 SDK 调用 OpenAI 兼容 /chat/completions 接口。

    相比手写 urllib，官方 SDK 自带超时/重试/结构化错误与类型定义。
    保持与原实现完全一致的输入输出契约，便于测试与回退。
    """
    from openai import OpenAI

    prompt = _LLM_SYSTEM + "\nCurrent good factors:\n" + "\n".join(pool_exprs[:5])
    # base_url 约定为形如 https://host/v1；SDK 自动拼接 /chat/completions。
    # 兼容用户填入完整 .../chat/completions 或缺少 /v1 的写法。
    base = api_base.rstrip("/")
    if base.endswith("/chat/completions"):
        base = base[: -len("/chat/completions")].rstrip("/")

    client = OpenAI(api_key=api_key, base_url=base, timeout=30.0, max_retries=1)
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.8,
        max_tokens=128,
    )
    txt = (resp.choices[0].message.content or "").strip()
    for line in txt.splitlines():
        line = line.strip().strip("`").strip()
        if line:
            return line
    raise ValueError("empty LLM response")


def _heuristic_propose(ctx: SharedContext, pool_exprs: List[str]) -> object:
    """无 API key 时的内置提案器：基于当前池因子做定向变异（模拟 LLM 改写）。"""
    rng = ctx.rng
    if pool_exprs and rng.random() < 0.7:
        from alphagen.data.parser import ExpressionParser
        from alphagen.config import OPERATORS
        parser = ExpressionParser(OPERATORS)
        try:
            base = parser.parse(rng.choice(pool_exprs))
            return mutate_expression(base, rng, max_depth=2)
        except Exception:
            pass
    return random_expression(rng, rng.randint(2, 4))


def run_llm(ctx: SharedContext, steps: int, n_updates: int,
            n_replace: int, api_key: str, api_base: str, model: str) -> dict:
    use_api = bool(api_key and api_base)
    mlog = MiningLogger(stage="llm")
    mlog.info("API 模式 " + api_base if use_api else "内置启发式模式（未配置 API key）", stage="llm")
    rounds = max(1, min(n_updates, steps))
    for r in range(rounds):
        batch = []
        for _ in range(n_replace):
            if use_api:
                try:
                    from alphagen.data.parser import ExpressionParser
                    from alphagen.config import OPERATORS
                    s = _llm_propose_via_api(
                        [str(e) for e in ctx.pool.exprs[:ctx.pool.size]], api_base, api_key, model
                    )
                    batch.append(ExpressionParser(OPERATORS).parse(s))
                    continue
                except Exception as ex:
                    mlog.warn(f"API 调用失败，回退启发式: {str(ex)[:80]}", stage="llm")
            batch.append(_heuristic_propose(ctx, [str(e) for e in ctx.pool.exprs[:ctx.pool.size]]))
        for e in batch:
            ctx.evaluate(e)
        if (r + 1) % 5 == 0 or r == 0:
            mlog.info(f"update={r+1}/{rounds} pool={ctx.pool.size} "
                      f"best_ic={ctx.pool.best_ic_ret:+.4f}", stage="llm")
    return ctx.result("llm")


# ---------------------------------------------------------------------------
# 统一 CLI
# ---------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(description="单标的/横截面因子挖掘（GP / LLM）")
    p.add_argument("--method", required=True, choices=["gp", "llm"])
    p.add_argument("--data", required=True)
    p.add_argument("--target_horizon", type=int, default=5)
    p.add_argument("--pool_capacity", type=int, default=10)
    p.add_argument("--pool_type", default="mse")
    p.add_argument("--l1_alpha", type=float, default=5e-3)
    p.add_argument("--ic_lower_bound", type=float, default=0.0)
    p.add_argument("--max_backtrack_days", type=int, default=60)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--train_end", default="")
    p.add_argument("--oos_start", default="")
    p.add_argument("--rank_ic", action="store_true")
    # 双口径：single=单标的时序IC(N=1)；cross=横截面面板IC(N>1)
    p.add_argument("--mode", choices=["single", "cross"], default="single",
                   help="single=单标的时序IC；cross=long面板横截面IC")
    p.add_argument("--min_stocks", type=int, default=5,
                   help="横截面模式：每日参与IC计算的最少有效标的数")
    # GP（官方 gplearn）
    p.add_argument("--population_size", type=int, default=100)
    p.add_argument("--init_depth_min", type=int, default=1)
    p.add_argument("--init_depth_max", type=int, default=3)
    p.add_argument("--p_crossover", type=float, default=0.7)
    p.add_argument("--p_subtree_mutation", type=float, default=0.1)
    p.add_argument("--tournament_size", type=int, default=20)
    p.add_argument("--p_hoist_mutation", type=float, default=0.1)
    p.add_argument("--p_point_mutation", type=float, default=0.1)
    p.add_argument("--p_point_replace", type=float, default=0.05)
    p.add_argument("--parsimony_coefficient", type=float, default=0.001)
    p.add_argument("--feature_windows", default="5,10,20,30,60",
                   help="预计算时序特征的窗口列表，逗号分隔")
    # LLM
    p.add_argument("--n_updates", type=int, default=20)
    p.add_argument("--n_replace", type=int, default=3)
    p.add_argument("--llm_api_key", default="")
    p.add_argument("--llm_api_base", default="")
    p.add_argument("--llm_model", default="gpt-3.5-turbo")
    p.add_argument("--save_dir", default="./out/single_asset")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    api_key = args.llm_api_key or os.environ.get("AG_LLM_API_KEY", "")
    api_base = args.llm_api_base or os.environ.get("AG_LLM_API_BASE", "")

    ctx = SharedContext(
        data=args.data, target_horizon=args.target_horizon,
        pool_capacity=args.pool_capacity, pool_type=args.pool_type,
        l1_alpha=args.l1_alpha, ic_lower_bound=args.ic_lower_bound,
        max_backtrack_days=args.max_backtrack_days, device=args.device,
        seed=args.seed, train_end=args.train_end, oos_start=args.oos_start,
        rank_ic=args.rank_ic, mode=args.mode, min_stocks=args.min_stocks,
    )

    t0 = time.time()
    if args.method == "gp":
        result = run_gp(
            ctx, args.steps, args.population_size, args.init_depth_min, args.init_depth_max,
            args.p_crossover, args.p_subtree_mutation, args.tournament_size,
            args.p_hoist_mutation, args.p_point_mutation, args.p_point_replace,
            args.parsimony_coefficient, args.feature_windows, args.rank_ic, args.seed,
        )
    elif args.method == "llm":
        result = run_llm(ctx, args.steps, args.n_updates, args.n_replace, api_key, api_base, args.llm_model)
    else:
        raise SystemExit(f"未知方法: {args.method}")

    result["elapsed_sec"] = round(time.time() - t0, 2)
    os.makedirs(args.save_dir, exist_ok=True)
    out_path = os.path.join(args.save_dir, f"{args.method}_pool.json")
    # 用样本外组合信号落盘真实收益/回撤，使 GP/LLM 与 RL/LGBM/Naive 在方法对比中同口径可比。
    from single_asset.trade_metrics import pool_backtest_metrics
    saved = ctx.pool.to_json_dict()
    # 交易口径与回测页默认一致（z_clip=3 / 双边各 0.0015 / ann=252），见 trade_metrics。
    saved["trade_metrics"] = pool_backtest_metrics(ctx.pool, ctx.calc_test)
    saved["method"] = args.method
    with open(out_path, "w") as f:
        json.dump(saved, f, indent=2, default=str)
    result["pool_path"] = out_path
    result["trade_metrics"] = saved["trade_metrics"]
    print("[RESULT_JSON] " + json.dumps(result, ensure_ascii=False))
    return result


if __name__ == "__main__":
    main()
