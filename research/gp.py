"""原论文 GP 基线（研究存档）—— 遗传规划符号回归。

依赖：pip install gplearn==0.4.3（PyPI 官方包）+ 本地 qlib 数据。
运行前提：需先准备好 qlib 横截面数据（AG_QLIB_DATA），本脚本为 KDD 2023 原论文
横截面口径基线，不参与当前单标的挖掘主链路。日常基线对比请直接用：
    python -m single_asset.all_methods --method gp
这里保留原论文算法实现，供需要对照原版 GP 时使用。
"""
import json
import os
from collections import Counter
from typing import Optional


def _env(name: str, default, cast=str):
    """读取环境变量并转型；API 通过环境变量把前端参数传进来。"""
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    try:
        return cast(v)
    except (TypeError, ValueError):
        return default

import numpy as np

from alphagen.data.expression import *
from alphagen.models.linear_alpha_pool import MseAlphaPool
from alphagen.utils.random import reseed_everything
from alphagen_generic.operators import funcs as generic_funcs
from alphagen_generic.features import *
from alphagen_qlib.calculator import QLibStockDataCalculator
from alphagen_qlib.stock_data import initialize_qlib
from gplearn.fitness import make_fitness
from gplearn.functions import make_function
from gplearn.genetic import SymbolicRegressor


funcs = [make_function(**func._asdict()) for func in generic_funcs]

instruments = _env("AG_GP_INSTRUMENTS", 'csi300')
seed = int(_env("AG_GP_SEED", 2))
reseed_everything(seed)

cache = {}
# device 可配：让无 GPU 环境也能跑基线（原来是写死 cuda:0）
device = torch.device(_env("AG_DEVICE", "cuda:0"))
initialize_qlib(_env("AG_QLIB_DATA", "~/.qlib/qlib_data/cn_data_2024h1"))
data_train = StockData(instruments, _env("AG_TRAIN_START", "2012-01-01"), _env("AG_TRAIN_END", "2021-12-31"), device=device)
data_test = StockData(instruments, _env("AG_TEST_START", "2022-01-01"), _env("AG_TEST_END", "2023-06-30"), device=device)
calculator_train = QLibStockDataCalculator(data_train, target)
calculator_test = QLibStockDataCalculator(data_test, target)

pool = MseAlphaPool(
    capacity=20,
    calculator=calculator_train,
    ic_lower_bound=None,
    l1_alpha=5e-3,
    device=device
)


def _metric(x, y, w):
    key = y[0]

    if key in cache:
        return cache[key]
    token_len = key.count('(') + key.count(')')
    if token_len > 20:
        return -1.

    expr = eval(key)
    try:
        ic = calculator_train.calc_single_IC_ret(expr)
    except OutOfDataRangeError:
        ic = -1.
    if np.isnan(ic):
        ic = -1.
    cache[key] = ic
    return ic


Metric = make_fitness(function=_metric, greater_is_better=True)


def try_single():
    top_key = Counter(cache).most_common(1)[0][0]
    expr = eval(top_key)
    ic_test, ric_test = calculator_test.calc_single_all_ret(expr)
    return {
        'ic_test': ic_test,
        'ric_test': ric_test
    }


def try_pool(capacity: int, mutual_ic_thres: Optional[float] = None):
    pool = MseAlphaPool(
        capacity=capacity,
        calculator=calculator_train,
        ic_lower_bound=None
    )
    exprs = []

    def acceptable(expr: str) -> bool:
        if mutual_ic_thres is None:
            return True
        return all(abs(pool.calculator.calc_mutual_IC(e, eval(expr))) <= mutual_ic_thres
                   for e in exprs)

    most_common = dict(Counter(cache).most_common(capacity if mutual_ic_thres is None else None))
    for key in most_common:
        if acceptable(key):
            exprs.append(eval(key))
            if len(exprs) >= capacity:
                break
    pool.force_load_exprs(exprs)

    ic_train, ric_train = pool.test_ensemble(calculator_train)
    ic_test, ric_test = pool.test_ensemble(calculator_test)
    return {
        "ic_train": ic_train,
        "ric_train": ric_train,
        "ic_test": ic_test,
        "ric_test": ric_test,
        "pool_state": pool.to_json_dict()
    }


generation = 0

def ev():
    global generation
    generation += 1
    directory = f"out/gp/{seed}"
    os.makedirs(directory, exist_ok=True)
    if generation % 4 != 0:
        return
    capacity = int(_env("AG_GP_CAPACITY", 20))
    res = {"pool": capacity, "res": try_pool(capacity, mutual_ic_thres=float(_env("AG_GP_MUTUAL_IC", 0.7)))}
    with open(f'{directory}/{generation}.json', 'w') as f:
        json.dump({'res': res, 'cache': cache}, f, indent=4)


if __name__ == '__main__':
    features = ['open_', 'close', 'high', 'low', 'volume', 'vwap']
    constants = [f'Constant({v})' for v in [-30., -10., -5., -2., -1., -0.5, -0.01, 0.01, 0.5, 1., 2., 5., 10., 30.]]
    terminals = features + constants

    X_train = np.array([terminals])
    y_train = np.array([[1]])

    est_gp = SymbolicRegressor(
        population_size=int(_env("AG_GP_POPULATION", 1000)),
        generations=int(_env("AG_GP_GENERATIONS", 40)),
        init_depth=(int(_env("AG_GP_INIT_DEPTH_MIN", 2)), int(_env("AG_GP_INIT_DEPTH_MAX", 6))),
        tournament_size=int(_env("AG_GP_TOURNAMENT", 600)),
        stopping_criteria=float(_env("AG_GP_STOPPING", 1.)),
        p_crossover=float(_env("AG_GP_P_CROSSOVER", 0.3)),
        p_subtree_mutation=float(_env("AG_GP_P_SUBTREE", 0.1)),
        p_hoist_mutation=float(_env("AG_GP_P_HOIST", 0.01)),
        p_point_mutation=float(_env("AG_GP_P_POINT", 0.1)),
        p_point_replace=float(_env("AG_GP_P_POINT_REPLACE", 0.6)),
        max_samples=float(_env("AG_GP_MAX_SAMPLES", 0.9)),
        verbose=1,
        parsimony_coefficient=float(_env("AG_GP_PARSIMONY", 0.)),
        random_state=seed,
        function_set=funcs,
        metric=Metric,  # type: ignore
        const_range=None,
        n_jobs=1
    )
    # 官方 gplearn 0.4.3 的 fit 无 callback 参数：改为训练完成后统一落盘一次。
    # （本地修改版曾在每代回调 ev() 保存中间结果；官方包不支持，故此处降级为末尾调用。）
    est_gp.fit(X_train, y_train)
    ev()
    print(est_gp._program.execute(X_train))
