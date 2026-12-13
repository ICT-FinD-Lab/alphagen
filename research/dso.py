"""原论文 DSO 基线（研究存档）—— 深度符号回归（TensorFlow 版）。

⚠ 运行前提：原版 DSO 依赖 tensorflow==1.14 / numpy<=1.19，仅支持 Python<=3.7，
   无法在当前 Python 3.11 环境安装。本脚本作为原论文算法实现存档保留，
   如需运行请在独立的 Python 3.8 + TF1.14 环境中安装原版 DSO 后执行。
   日常基线对比请直接用自研实现（无需 DSO 包、无需 qlib 数据）：
       python -m single_asset.all_methods --method dso
"""
import os
import numpy as np


def _env(name: str, default, cast=str):
    """读取环境变量并转型；API 通过环境变量把前端参数传进来。"""
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    try:
        return cast(v)
    except (TypeError, ValueError):
        return default


from alphagen.data.expression import *
from alphagen_qlib.calculator import QLibStockDataCalculator
from dso import DeepSymbolicRegressor
from dso.library import Token, HardCodedConstant
from dso import functions
from alphagen.models.linear_alpha_pool import MseAlphaPool
from alphagen.utils import reseed_everything
from alphagen_generic.operators import funcs as generic_funcs
from alphagen_generic.features import *
from alphagen_qlib.stock_data import initialize_qlib



funcs = {func.name: Token(complexity=1, **func._asdict()) for func in generic_funcs}
for i, feature in enumerate(['open', 'close', 'high', 'low', 'volume', 'vwap']):
    funcs[f'x{i+1}'] = Token(name=feature, arity=0, complexity=1, function=None, input_var=i)
for v in [-30., -10., -5., -2., -1., -0.5, -0.01, 0.01, 0.5, 1., 2., 5., 10., 30.]:
    funcs[f'Constant({v})'] = HardCodedConstant(name=f'Constant({v})', value=v)


instruments = _env("AG_DSO_INSTRUMENTS", 'csi300')
import sys
seed = int(_env("AG_DSO_SEED", sys.argv[1] if len(sys.argv) > 1 else 0))
reseed_everything(seed)

cache = {}
device = torch.device(_env("AG_DEVICE", 'cuda:0'))
initialize_qlib(_env("AG_QLIB_DATA", "~/.qlib/qlib_data/cn_data"))
data_train = StockData(instruments, _env("AG_TRAIN_START", '2009-01-01'), _env("AG_TRAIN_END", '2018-12-31'), device=device)
data_valid = StockData(instruments, '2019-01-01', '2019-12-31', device=device)
data_test = StockData(instruments, '2020-01-01', '2021-12-31', device=device)
calculator_train = QLibStockDataCalculator(data_train, target)
calculator_valid = QLibStockDataCalculator(data_valid, target)
calculator_test = QLibStockDataCalculator(data_test, target)


if __name__ == '__main__':
    X = np.array([['open_', 'close', 'high', 'low', 'volume', 'vwap']])
    y = np.array([[1]])
    functions.function_map = funcs

    pool = MseAlphaPool(
        capacity=int(_env("AG_DSO_CAPACITY", 10)),
        calculator=calculator_train,
        ic_lower_bound=None
    )

    class Ev:
        def __init__(self, pool):
            self.cnt = 0
            self.pool: MseAlphaPool = pool
            self.results = {}

        def alpha_ev_fn(self, key):
            expr = eval(key)
            try:
                ret = self.pool.try_new_expr(expr)
            except OutOfDataRangeError:
                ret = -1.
            finally:
                self.cnt += 1
                if self.cnt % 100 == 0:
                    test_ic = pool.test_ensemble(calculator_test)[0]
                    self.results[self.cnt] = test_ic
                    print(self.cnt, test_ic)
                return ret

    ev = Ev(pool)

    config = dict(
        task=dict(
            task_type='regression',
            function_set=list(funcs.keys()),
            metric='alphagen',
            metric_params=[lambda key: ev.alpha_ev_fn(key)],
        ),
        training={
            'n_samples': int(_env("AG_DSO_N_SAMPLES", 20000)),
            'batch_size': int(_env("AG_DSO_BATCH_SIZE", 128)),
            'epsilon': float(_env("AG_DSO_EPSILON", 0.05)),
        },
        prior={'length': {
            'min_': int(_env("AG_DSO_LENGTH_MIN", 2)),
            'max_': int(_env("AG_DSO_LENGTH_MAX", 20)),
            'on': True,
        }}
    )

    # Create the model
    model = DeepSymbolicRegressor(config=config)
    model.fit(X, y)

    print(ev.results)
