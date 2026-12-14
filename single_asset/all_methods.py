"""
统一单标的因子挖掘入口：所有方法共用一套数据/时序IC/因子池。

用法：
    python -m single_asset.all_methods --method gp  --data demo.csv --steps 2000
    python -m single_asset.all_methods --method dso --data demo.csv --steps 2000
    python -m single_asset.all_methods --method llm --data demo.csv --steps 2000
    python -m single_asset.all_methods --method harla --data demo.csv --steps 2000

方法说明：
    gp    遗传规划：种群 + 锦标赛选择 + 交叉 + 变异
    dso   深度符号回归：优先队列贪心束搜索（逐步扩展表达式树）
    llm   纯 LLM 迭代：有 API key 走 OpenAI 兼容接口，否则用内置启发式提案器
    harla RL+LLM：随机策略探索 + 周期性"改写最差因子"
    （single_asset_rl 仍用 single_asset.train 的 MaskablePPO，最优化路径）

评价与入池对所有人完全一致：SharedContext.evaluate() -> pool.try_new_expr()。
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import List

from single_asset.engine import (
    SharedContext, random_expression, mutate_expression, crossover_expression,
)


# ---------------------------------------------------------------------------
# GP：遗传规划
# ---------------------------------------------------------------------------
def run_gp(ctx: SharedContext, steps: int, population_size: int,
           init_depth_min: int, init_depth_max: int,
           p_crossover: float, p_subtree_mutation: float, seed: int) -> dict:
    rng = ctx.rng
    pop: List = [
        random_expression(rng, rng.randint(init_depth_min, init_depth_max))
        for _ in range(population_size)
    ]
    # 适应度 = 单因子时序 IC 的绝对值（方向可由池内权重反转）
    fitness = [abs(ctx.single_ic(e)) for e in pop]
    evaluated = 0
    for gen in range(max(1, steps // population_size)):
        # 评价整代（同时尝试入池）
        for e in pop:
            ctx.evaluate(e)
        evaluated += len(pop)
        # 锦标赛选择
        def select_one():
            a, b = rng.randrange(len(pop)), rng.randrange(len(pop))
            return pop[a] if fitness[a] >= fitness[b] else pop[b]

        new_pop, new_fit = [], []
        # 精英保留
        best_idx = max(range(len(pop)), key=lambda i: fitness[i])
        new_pop.append(pop[best_idx]); new_fit.append(fitness[best_idx])
        while len(new_pop) < population_size:
            r = rng.random()
            if r < p_crossover:
                child = crossover_expression(select_one(), select_one(), rng)
            elif r < p_crossover + p_subtree_mutation:
                child = mutate_expression(select_one(), rng)
            else:
                child = select_one()
            new_pop.append(child)
            new_fit.append(abs(ctx.single_ic(child)))
        pop, fitness = new_pop, new_fit
        if (gen + 1) % 5 == 0 or gen == 0:
            print(f"[gp] gen={gen+1} best_ic={max(fitness):+.4f} pool={ctx.pool.size} eval={ctx.n_eval}")
    return ctx.result("gp")


# ---------------------------------------------------------------------------
# DSO：深度符号回归（优先队列贪心束搜索）
# ---------------------------------------------------------------------------
def run_dso(ctx: SharedContext, steps: int, epsilon: float,
            length_min: int, length_max: int, seed: int) -> dict:
    """从简单表达式出发，用优先队列按 IC 贪心扩展，模拟 DSO 的序列符号搜索。"""
    rng = ctx.rng
    beam_width = 32
    # 初始种子：单特征
    seeds = [random_expression(rng, 0) for _ in range(beam_width)]
    frontier = []
    for e in seeds:
        ic = abs(ctx.single_ic(e))
        ctx.evaluate(e)
        frontier.append((ic, e))
    frontier.sort(key=lambda x: -x[0])
    best = frontier[0][0]
    for it in range(steps):
        # epsilon 探索：偶尔引入全新随机表达式
        if rng.random() < epsilon:
            cand = random_expression(rng, rng.randint(length_min, length_max))
        else:
            # 从 beam 中挑父代做逐步扩展
            parent = frontier[rng.randrange(min(len(frontier), 16))][1]
            cand = mutate_expression(parent, rng, max_depth=2)
        ic = abs(ctx.single_ic(cand))
        ctx.evaluate(cand)
        if ic > best:
            best = ic
        # 维护 beam
        frontier.append((ic, cand))
        frontier.sort(key=lambda x: -x[0])
        frontier = frontier[:beam_width]
        if (it + 1) % 200 == 0:
            print(f"[dso] step={it+1} best_ic={best:+.4f} pool={ctx.pool.size} eval={ctx.n_eval}")
    return ctx.result("dso")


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
    import urllib.request
    prompt = _LLM_SYSTEM + "\nCurrent good factors:\n" + "\n".join(pool_exprs[:5])
    data = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.8,
        "max_tokens": 128,
    }).encode()
    req = urllib.request.Request(
        api_base.rstrip("/") + "/chat/completions", data=data,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = json.loads(resp.read().decode())
    txt = body["choices"][0]["message"]["content"].strip()
    # 提取第一行非空的表达式
    for line in txt.splitlines():
        line = line.strip().strip("`").strip()
        if line:
            return line
    raise ValueError("empty LLM response")


def _heuristic_propose(ctx: SharedContext, pool_exprs: List[str]) -> object:
    """无 API key 时的内置提案器：基于当前池因子做定向变异（模拟 LLM 改写）。"""
    rng = ctx.rng
    if pool_exprs and rng.random() < 0.7:
        # 解析已有表达式是最稳妥的「改写」：用 parser 再变异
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
    print(f"[llm] {'API 模式 ' + api_base if use_api else '内置启发式模式（未配置 API key）'}")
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
                    print(f"[llm] API 调用失败，回退启发式: {str(ex)[:80]}")
            batch.append(_heuristic_propose(ctx, [str(e) for e in ctx.pool.exprs[:ctx.pool.size]]))
        for e in batch:
            ctx.evaluate(e)
        if (r + 1) % 5 == 0 or r == 0:
            print(f"[llm] update={r+1}/{rounds} pool={ctx.pool.size} best_ic={ctx.pool.best_ic_ret:+.4f}")
    return ctx.result("llm")


# ---------------------------------------------------------------------------
# HARLA：RL 探索 + 周期性「LLM 改写」
# ---------------------------------------------------------------------------
def run_harla(ctx: SharedContext, steps: int, llm_every_n_steps: int,
              drop_rl_n: int, llm_replace_n: int, seed: int) -> dict:
    """用随机策略做 RL 式探索，每 N 步淘汰最差因子并注入改写候选。"""
    rng = ctx.rng
    interval = max(1, llm_every_n_steps)
    for it in range(steps):
        cand = random_expression(rng, rng.randint(1, 4), 0.25)
        ctx.evaluate(cand)
        if (it + 1) % interval == 0:
            # 周期性 HARLA 干预：基于池内因子做批量改写
            good = [str(e) for e in ctx.pool.exprs[:ctx.pool.size]]
            for _ in range(llm_replace_n):
                ctx.evaluate(_heuristic_propose(ctx, good))
            print(f"[harla] step={it+1} 干预: 改写 {llm_replace_n} 条, pool={ctx.pool.size}, best_ic={ctx.pool.best_ic_ret:+.4f}")
        if (it + 1) % 500 == 0:
            print(f"[harla] step={it+1} pool={ctx.pool.size} eval={ctx.n_eval}")
    return ctx.result("harla")


# ---------------------------------------------------------------------------
# 统一 CLI
# ---------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(description="单标的统一因子挖掘（所有方法）")
    p.add_argument("--method", required=True, choices=["gp", "dso", "llm", "harla"])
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
    # GP
    p.add_argument("--population_size", type=int, default=100)
    p.add_argument("--init_depth_min", type=int, default=2)
    p.add_argument("--init_depth_max", type=int, default=4)
    p.add_argument("--p_crossover", type=float, default=0.3)
    p.add_argument("--p_subtree_mutation", type=float, default=0.1)
    p.add_argument("--mutual_ic_thres", type=float, default=0.7)
    # DSO
    p.add_argument("--epsilon", type=float, default=0.05)
    p.add_argument("--length_min", type=int, default=2)
    p.add_argument("--length_max", type=int, default=10)
    # LLM
    p.add_argument("--n_updates", type=int, default=20)
    p.add_argument("--n_replace", type=int, default=3)
    p.add_argument("--llm_api_key", default="")
    p.add_argument("--llm_api_base", default="")
    p.add_argument("--llm_model", default="gpt-3.5-turbo")
    # HARLA
    p.add_argument("--llm_every_n_steps", type=int, default=200)
    p.add_argument("--drop_rl_n", type=int, default=10)
    p.add_argument("--llm_replace_n", type=int, default=3)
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
        result = run_gp(ctx, args.steps, args.population_size, args.init_depth_min,
                        args.init_depth_max, args.p_crossover, args.p_subtree_mutation, args.seed)
    elif args.method == "dso":
        result = run_dso(ctx, args.steps, args.epsilon, args.length_min, args.length_max, args.seed)
    elif args.method == "llm":
        result = run_llm(ctx, args.steps, args.n_updates, args.n_replace, api_key, api_base, args.llm_model)
    elif args.method == "harla":
        result = run_harla(ctx, args.steps, args.llm_every_n_steps, args.drop_rl_n, args.llm_replace_n, args.seed)
    else:
        raise SystemExit(f"未知方法: {args.method}")

    result["elapsed_sec"] = round(time.time() - t0, 2)
    # 保存因子池
    import json as _json
    os.makedirs(args.save_dir, exist_ok=True)
    out_path = os.path.join(args.save_dir, f"{args.method}_pool.json")
    with open(out_path, "w") as f:
        _json.dump(ctx.pool.to_json_dict(), f, indent=2, default=str)
    result["pool_path"] = out_path
    print("[RESULT_JSON] " + _json.dumps(result, ensure_ascii=False))
    return result


if __name__ == "__main__":
    main()
