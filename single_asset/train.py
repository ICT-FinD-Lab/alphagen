"""
单标的因子挖掘训练入口（对照原 scripts/rl.py）。

依赖安装（比原项目轻，不需要 qlib / baostock）：
    pip install torch numpy pandas gymnasium stable-baselines3 sb3_contrib fire

运行：
    PYTHONPATH=. python3.11 -m single_asset.train --data ./btc_1d.parquet --target_horizon 5
    （也支持 --csv ./btc_1d.csv；--data 与 --csv 按扩展名自动识别 csv/parquet/feather）

与 scripts/rl.py 的差异（只有三处，见文末注释）：
    1) 数据：load_data（支持 csv/parquet/feather） 取代 StockData + Qlib
    2) 计算器：TimeSeriesAlphaCalculator 取代 QLibStockDataCalculator
    3) 评价/日志：test 集 IC 用时序口径；去掉 LLM 相关（可保留）
"""
import os
import json
from datetime import datetime
from typing import List

import fire
import numpy as np
import torch
from sb3_contrib.ppo_mask import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback

from alphagen.config import MAX_EXPR_LENGTH
from alphagen.data.expression import Expression, Feature, Ref
from alphagen_qlib.stock_data import FeatureType
from alphagen.models.linear_alpha_pool import MseAlphaPool
from alphagen.rl.env.wrapper import AlphaEnv
from alphagen.rl.env.core import AlphaEnvCore
from alphagen.rl.policy import LSTMSharedNet
from alphagen.utils import reseed_everything

from single_asset.data import load_data
from single_asset.calculator import TimeSeriesAlphaCalculator


class EvalCallback(BaseCallback):
    """每个 rollout 结束：在样本外时间段上评估组合时序 IC，并保存 checkpoint。"""

    def __init__(self, save_path: str, test_calculators: list, verbose: int = 1):
        super().__init__(verbose)
        self.save_path = save_path
        self.test_calculators = test_calculators
        os.makedirs(save_path, exist_ok=True)

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        pool = self.env_core.pool
        self.logger.record("pool/size", pool.size)
        self.logger.record("pool/best_ic", pool.best_ic_ret)
        for i, c in enumerate(self.test_calculators, start=1):
            ic, ric = pool.test_ensemble(c)
            self.logger.record(f"oos/ic_{i}", ic)
            self.logger.record(f"oos/rank_ic_{i}", ric)
        path = os.path.join(self.save_path, f"{self.num_timesteps}_steps")
        self.model.save(path)
        with open(f"{path}_pool.json", "w") as f:
            json.dump(pool.to_json_dict(), f, indent=2, default=str)

    @property
    def env_core(self) -> AlphaEnvCore:
        return self.training_env.envs[0].unwrapped


def run(
    data: str = "",
    csv: str = "",
    target_horizon: int = 5,
    pool_capacity: int = 10,
    steps: int = 100_000,
    device: str = "cpu",
    train_end: str = "2023-12-31",
    oos_start: str = "2024-01-01",
    seed: int = 0,
):
    """单标的时序因子挖掘。

    Parameters
    ----------
    data : str
        OHLCV 数据文件，支持 .csv / .csv.gz / .parquet / .feather（按扩展名自动识别）。
        含 date/open/high/low/close/volume 列即可，vwap 可缺省。
    csv : str
        向后兼容的旧参数名（等价于 data）。二选一填写即可。
    target_horizon : int
        预测未来 N 根 K 线的收益（按你的调仓周期选：日线5=1周，加密可更长）。
    train_end / oos_start : str
        按时间切分训练集与样本外集（时序任务必须按时间切，不能随机切）。
    """
    data_path = data or csv
    if not data_path:
        raise ValueError("请用 --data（或旧的 --csv）指定数据文件路径。")
    reseed_everything(seed)
    dev = torch.device(device)
    max_future = max(30, target_horizon + 5)

    data_all = load_data(data_path, max_backtrack_days=60, max_future_days=max_future, device=dev)
    dates = data_all.dates

    def subset(d0, d1):
        s = int(dates.searchsorted(d0)) if d0 else 0
        e = int(dates.searchsorted(d1)) if d1 else data_all.n_days
        # 注意：切片作用在“有效交易日”坐标系上
        return data_all[s:e]

    train_data = subset(None, train_end)
    oos_data = subset(oos_start, None)
    print(f"[data] 训练 {train_data.n_days} 天 / 样本外 {oos_data.n_days} 天")

    close = Feature(FeatureType.CLOSE)
    # ★ 关键：单标的的 target = 未来 h 根 K 线的收益。负 delta 表示前视。
    target = Ref(close, -target_horizon) / close - 1.0

    calc_train = TimeSeriesAlphaCalculator(train_data, target=target)
    calc_oos = TimeSeriesAlphaCalculator(oos_data, target=target)

    pool = MseAlphaPool(
        capacity=pool_capacity,
        calculator=calc_train,
        ic_lower_bound=None,
        l1_alpha=5e-3,
        device=dev,
    )
    env = AlphaEnv(pool=pool, device=dev, print_expr=True)

    ts = datetime.now().strftime("%Y%m%d%H%M%S")
    save_path = f"./out/single_asset/{ts}"
    callback = EvalCallback(save_path, [calc_oos])

    model = MaskablePPO(
        "MlpPolicy", env,
        policy_kwargs=dict(
            features_extractor_class=LSTMSharedNet,
            features_extractor_kwargs=dict(n_layers=2, d_model=128, dropout=0.1, device=dev),
        ),
        gamma=1.0, ent_coef=0.01, batch_size=128,
        device=dev, verbose=1,
    )
    model.learn(total_timesteps=steps, callback=callback)
    print(f"[done] 因子池已保存到 {save_path}")


# ---------------------------------------------------------------------------
# 与原 scripts/rl.py 的差异对照（“改哪里”就这三处）：
#   1) 数据：原 = StockData(instrument='csi300', ...) + initialize_qlib(...)
#            新 = load_data(...).subset(...)         —— 去掉 Qlib / baostock
#   2) 计算器：原 = QLibStockDataCalculator(...)      —— 横截面 IC
#            新 = TimeSeriesAlphaCalculator(...)     —— 时序 IC（核心）
#   3) 数据切分：原 = 按时间段建多个 calculator 做 test
#               新 = 同样按时间切，但强调“训练/样本外严格时间隔离”
#   其余（env / action mask / policy / PPO / alpha_pool）一字未改。
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    fire.Fire(run)
