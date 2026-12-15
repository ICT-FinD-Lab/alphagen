"""
买入持有 Naive 基线 —— 两种评价口径（单标的 / 横截面等权组合）。

它回答一个最朴素的问题
----------------------
「如果什么因子都不挖、不做任何预测，只在样本外起点买入并一直持有到期末，
  能拿到多少收益？」

它不是代码意义上的基类，而是实验意义上的**对照基线（benchmark）**：
    - 无任何预测信号，全程不调仓、不择时；
    - IC 恒为 0（信号恒定），因此不能用 IC 与挖掘方法比较；
    - 用累计收益 / 年化收益 / 夏普 / 最大回撤衡量，
      作为「不折腾」的下限，检验 RL / GP / LLM 挖出的策略是否真的跑赢买入不动。

公平性（与 alpha158_lgbm 基线、挖掘方法共用同一套切分）
------------------------------------------------------
1. 复用 alpha158_lgbm._split_positions：样本外起点与训练区间留出 h 天 gap。
2. 单标的：从 OOS 首根 K 线收盘价买入，持有到最后一根。
3. 横截面：long 面板按首个 OOS 交易日等权买入全部标的，之后不再调仓，
   组合净值 = 各标的 (P_t / P_买入) 的等权平均（买入后权重自然漂移，非每日再平衡）。

运行示例
--------
    python -m single_asset.naive_baseline --mode single --data demo.csv
    python -m single_asset.naive_baseline --mode cross --data panel.csv --oos_start 2024-01-01
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import List

import numpy as np
import pandas as pd

from single_asset.alpha158_lgbm import _split_positions

EPS = 1e-12
_ANN = 252  # 年化交易日，与回测页默认值一致


# ---------------------------------------------------------------------------
# 净值指标（买入持有组合的净值序列 → 收益/风险指标）
# ---------------------------------------------------------------------------
def equity_metrics(equity: List[float], ann: int = _ANN) -> dict:
    """由净值序列算累计收益、年化收益、年化波动、夏普、最大回撤。"""
    eq = np.asarray(equity, dtype=float).reshape(-1)
    eq = eq[np.isfinite(eq)]
    if eq.size < 2 or eq[0] <= 0:
        return {
            "total_return": 0.0, "annual_return": 0.0, "annual_vol": 0.0,
            "sharpe": 0.0, "max_drawdown": 0.0, "n_points": int(eq.size),
        }
    rets = eq[1:] / eq[:-1] - 1.0
    total = float(eq[-1] / eq[0] - 1.0)
    years = (eq.size - 1) / float(ann)
    cagr = float((eq[-1] / eq[0]) ** (1.0 / years) - 1.0) if years > 0 else 0.0
    sd = float(np.std(rets, ddof=1)) if rets.size > 1 else 0.0
    vol = sd * float(np.sqrt(ann))
    sharpe = float(np.mean(rets) / sd * np.sqrt(ann)) if sd > EPS else 0.0
    peak = np.maximum.accumulate(eq)
    mdd = float(np.min(eq / peak - 1.0))
    return {
        "total_return": round(total, 6),
        "annual_return": round(cagr, 6),
        "annual_vol": round(vol, 6),
        "sharpe": round(sharpe, 6),
        "max_drawdown": round(mdd, 6),
        "n_points": int(eq.size),
    }


def _normalize_single_frame(data_file: str) -> pd.DataFrame:
    """读取并规范化单标的 OHLCV（与 alpha158_lgbm 完全相同的口径）。"""
    from single_asset.data import read_frame

    raw = read_frame(data_file)
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    rename = {"datetime": "date", "time": "date", "price": "close", "vol": "volume", "v": "volume"}
    raw = raw.rename(columns={c: rename.get(c, c) for c in raw.columns})
    need = {"open", "high", "low", "close", "volume"}
    missing = need - set(raw.columns)
    if missing:
        raise ValueError(f"Naive 基线缺少必要列: {missing}")
    if "date" in raw.columns:
        raw = raw.set_index("date")
    raw.index = pd.to_datetime(raw.index)
    return raw.sort_index().dropna(subset=["open", "high", "low", "close", "volume"])


def _save(result: dict, save_dir: str, filename: str) -> str:
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, filename)
    with open(path, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    return path


# ---------------------------------------------------------------------------
# 单标的：买入持有
# ---------------------------------------------------------------------------
def run_single_naive(
    data_file: str,
    target_horizon: int = 5,
    train_end: str = "",
    oos_start: str = "",
    save_dir: str = "./out/single_asset",
) -> dict:
    """单标的买入持有：OOS 首根收盘价买入，持有到最后一根。"""
    raw = _normalize_single_frame(data_file)
    close = raw["close"].astype(float)
    n = len(raw)
    _, split, how = _split_positions(n, oos_start, train_end, target_horizon, pd.Index(raw.index))
    buy_idx = min(int(split), n - 1)
    prices = close.iloc[buy_idx:].to_numpy(dtype=float)
    prices = prices[np.isfinite(prices)]
    if prices.size < 3:
        raise ValueError(
            f"样本外有效价格不足（{prices.size} 根），无法计算买入持有。"
            f"请增大数据或调整 oos_start/train_end。"
        )
    buy_price = float(prices[0])
    equity = prices / buy_price
    metrics = equity_metrics(equity)
    result = {
        "method": "naive",
        "model": "buy-and-hold",
        "mode": "single",
        "target_horizon": target_horizon,
        "n_days": int(n),
        "n_oos": int(prices.size),
        "split": how,
        "buy_date": str(raw.index[buy_idx].date()),
        "buy_price": round(buy_price, 6),
        "last_price": round(float(prices[-1]), 6),
        "oos_ic": 0.0,
        "oos_rank_ic": 0.0,
        **metrics,
        "equity": [round(float(x), 6) for x in equity[::max(1, len(equity) // 160)]],
        "compare_note": (
            "Naive 为恒定信号（IC 恒为 0），请用 total_return/annual_return/"
            "sharpe/max_drawdown 与挖掘策略及 Alpha158+LGBM 的样本外表现对比。"
        ),
    }
    result["result_path"] = _save(result, save_dir, "naive_single.json")
    return result


# ---------------------------------------------------------------------------
# 横截面：等权买入全部标的后持有
# ---------------------------------------------------------------------------
def run_cross_naive(
    data_file: str,
    target_horizon: int = 5,
    train_end: str = "",
    oos_start: str = "",
    save_dir: str = "./out/single_asset",
) -> dict:
    """横截面买入持有：首个 OOS 交易日等权买入全部标的，之后不调仓。"""
    from single_asset.alpha158 import _read_panel

    panel = _read_panel(data_file)
    close_w = panel.pivot(index="date", columns="instrument", values="close").sort_index()
    dates = close_w.index
    _, split, how = _split_positions(len(dates), oos_start, train_end, target_horizon, dates)
    buy_idx = min(int(split), len(dates) - 1)
    prices = close_w.iloc[buy_idx:]
    # 买入价为各标的首个有效价；首日无价的标的不参与
    first_valid = prices.iloc[0].dropna()
    prices = prices[first_valid.index]
    if prices.shape[1] < 1:
        raise ValueError("首个样本外交易日没有任何有效标的价格。")
    norm = prices / prices.iloc[0]
    equity = norm.mean(axis=1).dropna()  # 等权买入后不动：各标的相对买入价的等权平均
    if equity.size < 3:
        raise ValueError(
            f"样本外有效交易日不足（{equity.size} 天），无法计算买入持有。"
            f"请增大面板数据或调整 oos_start/train_end。"
        )
    eq = equity.to_numpy(dtype=float)
    metrics = equity_metrics(eq)
    result = {
        "method": "naive",
        "model": "buy-and-hold-equal-weight",
        "mode": "cross",
        "target_horizon": target_horizon,
        "n_days": int(len(dates)),
        "n_instruments": int(close_w.shape[1]),
        "n_oos_days": int(eq.size),
        "split": how,
        "buy_date": str(dates[buy_idx].date()),
        "oos_ic": 0.0,
        "oos_rank_ic": 0.0,
        **metrics,
        "equity": [round(float(x), 6) for x in eq[::max(1, len(eq) // 160)]],
        "compare_note": (
            "横截面 Naive 为等权买入全部标的后一直持有的组合净值；恒定信号 IC 恒为 0，"
            "请用收益/夏普/回撤与横截面挖掘方法及 Alpha158+LGBM 对比。"
        ),
    }
    result["result_path"] = _save(result, save_dir, "naive_cross.json")
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="买入持有 Naive 基线（单标的 / 横截面等权）")
    p.add_argument("--mode", choices=["single", "cross"], default="single")
    p.add_argument("--data", required=True, help="单标的 CSV/Parquet 或横截面 long 面板 CSV")
    p.add_argument("--target_horizon", type=int, default=5)
    p.add_argument("--train_end", default="")
    p.add_argument("--oos_start", default="")
    p.add_argument("--save_dir", default="./out/single_asset")
    return p


def main(argv=None) -> dict:
    a = build_parser().parse_args(argv)
    t0 = time.time()
    common = dict(
        data_file=a.data, target_horizon=a.target_horizon,
        train_end=a.train_end, oos_start=a.oos_start, save_dir=a.save_dir,
    )
    result = run_single_naive(**common) if a.mode == "single" else run_cross_naive(**common)
    result["elapsed_sec"] = round(time.time() - t0, 2)
    print("[RESULT_JSON] " + json.dumps(result, ensure_ascii=False, default=str))
    return result


if __name__ == "__main__":
    main()
