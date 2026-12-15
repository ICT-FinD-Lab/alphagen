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

import fire
import torch
from sb3_contrib.ppo_mask import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback

from alphagen.data.expression import Feature, Ref
from alphagen.data.feature_type import FeatureType
from alphagen.models.linear_alpha_pool import MseAlphaPool, MeanStdAlphaPool
from alphagen.rl.env.wrapper import AlphaEnv
from alphagen.rl.env.core import AlphaEnvCore
from alphagen.rl.policy import build_features_extractor, POLICY_NETWORKS
from alphagen.utils import reseed_everything, configure_threads
from alphagen.utils.mining_log import MiningLogger

from single_asset.data import load_data
from single_asset.panel_data import load_panel
from single_asset.calculator import TimeSeriesAlphaCalculator, CrossSectionAlphaCalculator


class EvalCallback(BaseCallback):
    """每个 rollout 结束：在样本外时间段上评估组合时序 IC，并保存 checkpoint。"""

    def __init__(self, save_path: str, test_calculators: list, verbose: int = 1,
                 save_freq: int = 1, mlog=None):
        super().__init__(verbose)
        self.save_path = save_path
        self.test_calculators = test_calculators
        self.save_freq = max(1, int(save_freq))  # 每 N 个 rollout 存一次完整模型
        self._rollout_cnt = 0
        self.mlog = mlog  # 可选：结构化里程碑日志发射器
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
            if self.mlog is not None:
                self.mlog.info(
                    f"rollout={self._rollout_cnt + 1} steps={self.num_timesteps} "
                    f"oos_ic_{i}={float(ic):+.4f} oos_rank_ic_{i}={float(ric):+.4f} "
                    f"pool_size={pool.size}",
                    stage="eval",
                )

        self._rollout_cnt += 1
        # 因子池 JSON 很轻（几 KB），每个 rollout 都写，保留完整快照；
        # 完整 PPO 模型较大（含优化器状态），按 save_freq 降频保存以减少 I/O。
        path = os.path.join(self.save_path, f"{self.num_timesteps}_steps")
        # 用样本外组合信号落盘真实收益/回撤，使 RL 与其它方法在方法对比中同口径可比。
        from single_asset.trade_metrics import pool_backtest_metrics
        saved = pool.to_json_dict()
        saved["trade_metrics"] = pool_backtest_metrics(
            pool, self.test_calculators[0] if self.test_calculators else self.env_core.pool.calculator
        )
        saved["method"] = "single_asset_rl"
        with open(f"{path}_pool.json", "w") as f:
            json.dump(saved, f, indent=2, default=str)
        if self._rollout_cnt % self.save_freq == 0:
            self.model.save(path)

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
    policy: str = "lstm",
    n_layers: int = 2,
    d_model: int = 128,
    n_head: int = 4,
    d_ffn: int = 256,
    dropout: float = 0.1,
    pool_mode: str = "masked",
    pool_type: str = "mse",
    l1_alpha: float = 5e-3,
    gamma: float = 1.0,
    ent_coef: float = 0.01,
    batch_size: int = 128,
    max_backtrack_days: int = 60,
    ic_lower_bound: float = 0.0,
    rank_ic: bool = False,
    mode: str = "single",
    min_stocks: int = 5,
    save_dir: str = "./out/single_asset",
    torch_threads: int = 4,
    save_freq: int = 1,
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
    policy : str
        策略网络"换脑子"：lstm / transformer / decoder（大小写不敏感）。
        三者都来自 alphagen.rl.policy，仅结构不同，动作屏蔽/因子池/PPO 完全复用。
    n_layers / d_model / n_head / d_ffn / dropout :
        网络超参。n_head、d_ffn 仅 transformer/decoder 使用；d_model 需被 n_head 整除。
    pool_mode : str
        仅 transformer/decoder 使用的序列池化模式："masked"(默认)只对有效 token 求
        平均，修复 padding 稀释信号并配合 padding 裁剪提速；"mean" 保留旧行为供 A/B。
    torch_threads : int
        PyTorch intra-op 线程上限（默认 4）。RL 的小批量 backward + 单条前向
        不适合用满所有核；实测 4 线程比默认 5 线程快约 15%，比 8 线程快近 3 倍。
        设 0 表示不干预（沿用 PyTorch 默认）。
    save_freq : int
        每 N 个 rollout 保存一次完整 PPO 模型（默认 1=每个都存）。长训练可调大
        以减少磁盘 I/O；轻量因子池 JSON 始终每个 rollout 都写。
    """
    # ★ 线程治理必须在任何 torch 并行计算前完成（PPO 小批量 backward 的关键优化）。
    if torch_threads and torch_threads > 0:
        configure_threads(max_threads=torch_threads, verbose=True)
    policy_key = (policy or "lstm").lower()
    if policy_key not in POLICY_NETWORKS:
        raise ValueError(f"未知策略网络 {policy!r}，可选: {list(POLICY_NETWORKS.keys())}")
    mlog = MiningLogger(stage="rl")
    mlog.info(f"使用策略网络: {policy_key} — {POLICY_NETWORKS[policy_key]['desc']}", stage="policy")
    data_path = data or csv
    if not data_path:
        raise ValueError("请用 --data（或旧的 --csv）指定数据文件路径。")
    reseed_everything(seed)
    dev = torch.device(device)
    max_future = max(30, target_horizon + 5)

    mode_key = "cross" if str(mode).lower() == "cross" else "single"
    load_fn = load_panel if mode_key == "cross" else load_data
    data_all = load_fn(data_path, max_backtrack_days=max_backtrack_days, max_future_days=max_future, device=dev)
    dates = data_all.dates

    def subset(d0, d1):
        s = int(dates.searchsorted(d0)) if d0 else 0
        e = int(dates.searchsorted(d1)) if d1 else data_all.n_days
        # 注意：切片作用在“有效交易日”坐标系上
        return data_all[s:e]

    train_data = subset(None, train_end)
    oos_data = subset(oos_start, None)
    # 日期越界回退：数据日期不含默认切分点时（如 2019 数据配 2023 默认），退回 80/20
    if train_data.n_days < 20 or oos_data.n_days < 5:
        cut = max(20, int(data_all.n_days * 0.8))
        cut = min(cut, data_all.n_days - 5)
        train_data, oos_data = data_all[:cut], data_all[cut:]
        mlog.warn(f"日期切分越界，回退 80/20：训练 {train_data.n_days} / 样本外 {oos_data.n_days}", stage="data")
    mlog.info(f"mode={mode_key} · 标的数={data_all.n_stocks} · 训练 {train_data.n_days} 天 / 样本外 {oos_data.n_days} 天", stage="data")

    close = Feature(FeatureType.CLOSE)
    # ★ 关键：target = 未来 h 根 K 线的收益。负 delta 表示前视。两种口径共用同一目标。
    target = Ref(close, -target_horizon) / close - 1.0

    # ★ 双口径装配：同一 target 表达式，single=时序IC / cross=横截面IC
    if mode_key == "cross":
        calc_cls = lambda d: CrossSectionAlphaCalculator(
            d, target=target, rank_ic=rank_ic, min_stocks=min_stocks
        )
    else:
        calc_cls = lambda d: TimeSeriesAlphaCalculator(d, target=target, rank_ic=rank_ic)
    calc_train = calc_cls(train_data)
    calc_oos = calc_cls(oos_data)

    # ★ 因子池类型可选：mse / mean_std（原来是死代码，现暴露到前端）
    pool_key = (pool_type or "mse").lower().replace("-", "_")
    pool_cls = {"mse": MseAlphaPool, "mean_std": MeanStdAlphaPool}.get(pool_key)
    if pool_cls is None:
        raise ValueError(f"未知因子池类型 {pool_type!r}，可选: mse / mean_std")
    mlog.info(f"使用因子池: {pool_key} ({pool_cls.__name__}), l1_alpha={l1_alpha}", stage="pool")
    pool = pool_cls(
        capacity=pool_capacity,
        calculator=calc_train,
        ic_lower_bound=(ic_lower_bound if ic_lower_bound > 0 else None),
        l1_alpha=l1_alpha,
        device=dev,
    )
    env = AlphaEnv(pool=pool, device=dev, print_expr=True)

    ts = datetime.now().strftime("%Y%m%d%H%M%S")
    save_path = f"{save_dir.rstrip('/')}/{ts}"
    callback = EvalCallback(save_path, [calc_oos], save_freq=save_freq, mlog=mlog)

    # ★ 换脑子：按 policy 名称装配特征提取器（lstm / transformer / decoder）
    policy_kwargs = build_features_extractor(
        policy=policy_key, device=dev, n_layers=n_layers, d_model=d_model,
        n_head=n_head, d_ffn=d_ffn, dropout=dropout, pool_mode=pool_mode,
    )
    model = MaskablePPO(
        "MlpPolicy", env,
        policy_kwargs=policy_kwargs,
        gamma=gamma, ent_coef=ent_coef, batch_size=batch_size,
        device=dev, verbose=1,
    )
    model.learn(total_timesteps=steps, callback=callback)
    mlog.ok(f"因子池已保存到 {save_path}", stage="done")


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
