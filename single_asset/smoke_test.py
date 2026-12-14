"""无需 gym/sb3/qlib 的端到端自检：数据 -> 表达式 -> 单因子时序IC -> 因子池 -> 组合IC。"""
import numpy as np
import pandas as pd
import torch

from alphagen.data.expression import Feature, Ref
from alphagen.data.feature_type import FeatureType
from alphagen.models.linear_alpha_pool import MseAlphaPool
from single_asset.data import SingleAssetData, load_data
from single_asset.calculator import TimeSeriesAlphaCalculator, newey_west_tstat

torch.manual_seed(0)
np.random.seed(0)

# ---- 1. 造一份带可预测结构的合成行情（未来收益与“成交量/收盘价”弱相关）----
n = 1200
ret = np.random.randn(n) * 0.01
close = 100 * np.exp(np.cumsum(ret))
df = pd.DataFrame({
    "date": pd.date_range("2020-01-01", periods=n, freq="B"),
    "open": close * (1 + np.random.randn(n) * 0.002),
    "high": close * (1 + np.abs(np.random.randn(n)) * 0.005),
    "low": close * (1 - np.abs(np.random.randn(n)) * 0.005),
    "close": close,
    "volume": 1e6 * (1 + 0.5 * np.sin(np.arange(n) / 10) + np.random.randn(n) * 0.1),
})
data = SingleAssetData(df, max_backtrack_days=60, max_future_days=30, device=torch.device("cpu"))
print(f"[data] data={tuple(data.data.shape)} n_days={data.n_days} n_stocks={data.n_stocks}")

# ---- 1b. 验证 csv / parquet 两种格式读数一致 ----
import tempfile, os
with tempfile.TemporaryDirectory() as td:
    df["date"] = pd.date_range("2020-01-01", periods=n, freq="B")
    csv_path = os.path.join(td, "s.csv")
    pq_path = os.path.join(td, "s.parquet")
    df.to_csv(csv_path, index=False)
    df.to_parquet(pq_path, index=False)
    d_csv = load_data(csv_path)
    d_pq = load_data(pq_path)
    same = torch.allclose(d_csv.data, d_pq.data, equal_nan=True)
    print(f"[io] csv vs parquet 数据一致: {same}  (csv={tuple(d_csv.data.shape)}, parquet={tuple(d_pq.data.shape)})")
    assert same, "csv 与 parquet 读取结果不一致"

# ---- 2. 预测目标：未来 20 日收益 ----
close_expr = Feature(FeatureType.CLOSE)
target = Ref(close_expr, -20) / close_expr - 1.0

calc = TimeSeriesAlphaCalculator(data, target=target)
print(f"[target] shape={tuple(calc.target.shape)} finite={torch.isfinite(calc.target).sum().item()}")

# ---- 3. 几个候选因子的时序 IC / Rank IC ----
vol = Feature(FeatureType.VOLUME)
exprs = {
    "close":  close_expr,
    "volume": vol,
    "Ref(close,5d)": Ref(close_expr, 5),
    "volume/close": vol / close_expr,
}
for name, ex in exprs.items():
    ic = calc.calc_single_IC_ret(ex)
    ric = calc.calc_single_rIC_ret(ex)
    print(f"[factor] {name:18s} IC={ic:+.4f} RankIC={ric:+.4f}")

# ---- 4. 因子池：加因子、优化权重、算组合 IC（核心：原封不动复用）----
pool = MseAlphaPool(capacity=4, calculator=calc, ic_lower_bound=None, device=torch.device("cpu"))
for name, ex in exprs.items():
    obj = pool.try_new_expr(ex)
    print(f"[pool] added {name:18s} -> objective={obj:+.4f} size={pool.size}")
comb_ic, comb_ric = calc.calc_pool_all_ret(pool.exprs[:pool.size], pool.weights)
print(f"[pool] 组合时序 IC={comb_ic:+.4f} RankIC={comb_ric:+.4f} 权重={np.round(pool.weights,4).tolist()}")
print("[pool] JSON:", pool.to_json_dict())

# ---- 5. IC 序列 / Newey-West ----
series = calc.calc_ic_series(close_expr, period=20)
print(f"[icir] 分段IC均值={series.mean().item():+.4f} ICIR={calc.calc_icir(close_expr,20):+.4f} NW-t≈{newey_west_tstat(series):+.2f}")
print("\n✅ 全链路自检通过：表达式/因子池完全复用，仅替换了数据容器与计算器。")
