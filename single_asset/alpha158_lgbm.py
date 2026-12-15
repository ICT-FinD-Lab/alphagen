"""
Alpha158 + LightGBM 监督学习基线 —— 两种评价口径（单标的时序 / 横截面）。

它回答一个关键问题
------------------
「自动因子挖掘（GP / RL / LLM）挖出的表达式因子，
  能不能超过『一堆经典手工因子 + 一个强监督学习模型』？」

本模块就是那个强对手：
    - 特征 X：Qlib Alpha158 的 158 个价量因子（复用 alpha158.compute_alpha158）
    - 标签 y：未来 h 日收益 close[t+h]/close[t]-1（与因子挖掘完全相同的 target）
    - 模型  ：LightGBM 梯度提升树（监督学习，拟合 X -> y）
    - 评价  ：样本外 IC（复用 single_asset.calculator 的同一套 IC 函数）

公平性保证（否则比较没有意义）
------------------------------
1. 同一目标：y = close[t+h]/close[t]-1，h 与挖掘方法一致。
2. 同一 IC 口径：时序 Pearson/Rank IC 或横截面 IC，函数直接复用。
3. 严格时间隔离：训练样本的标签不得超过切分点（t+h <= split-1），
   训练与样本外之间天然空出 h 天，杜绝未来信息泄漏。
4. 同一份数据、同一套因子计算，唯一的差别只是「手工因子+GBDT」 vs 「挖掘出的表达式」。

两种口径
--------
1) single：一条 OHLCV，每天一个样本，样本外算时序 IC/RankIC/ICIR。
2) cross ：long 面板(date,instrument,OHLCV)，每个 (日,标的) 一个样本，
           样本外每天算横截面 IC，再对时间平均——Qlib Alpha158 原始口径。

运行示例
--------
    python -m single_asset.alpha158_lgbm --mode single --data demo.csv
    python -m single_asset.alpha158_lgbm --mode single --data btc.parquet --target_horizon 5 \
        --num_leaves 31 --n_estimators 300 --oos_start 2024-01-01
    python -m single_asset.alpha158_lgbm --mode cross --data panel.csv
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from single_asset.alpha158 import WINDOWS, compute_alpha158
from single_asset.calculator import newey_west_tstat, ts_pearsonr, ts_spearmanr


EPS = 1e-12


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------
def _corr(a: np.ndarray, b: np.ndarray, rank_ic: bool) -> float:
    """单组样本相关系数（横截面逐日用）。"""
    a = np.asarray(a, dtype=float).reshape(-1)
    b = np.asarray(b, dtype=float).reshape(-1)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if a.size < 3:
        return 0.0
    if rank_ic:
        from scipy.stats import spearmanr
        r = float(spearmanr(a, b).statistic)
    else:
        r = float(np.corrcoef(a, b)[0, 1])
    return r if np.isfinite(r) else 0.0


def _timeseries_ic(pred, y, rank_ic: bool) -> float:
    """单标的时序 IC：复用本项目 calculator 的同一函数，保证口径一致。"""
    p = torch.as_tensor(np.asarray(pred, dtype=float).reshape(-1), dtype=torch.float64)
    yy = torch.as_tensor(np.asarray(y, dtype=float).reshape(-1), dtype=torch.float64)
    return float(ts_spearmanr(p, yy) if rank_ic else ts_pearsonr(p, yy))


def _icir(pred, y, rank_ic: bool, period: int = 20) -> float:
    """把时序切成不重叠片段，逐段算 IC，返回 mean/std（ICIR）。"""
    p = np.asarray(pred, dtype=float).reshape(-1)
    yy = np.asarray(y, dtype=float).reshape(-1)
    ics = []
    for s in range(0, p.size, period):
        ics.append(_corr(p[s:s + period], yy[s:s + period], rank_ic))
    if len(ics) < 2:
        return 0.0
    sd = float(np.std(ics))
    return float(np.mean(ics) / sd) if sd > EPS else 0.0


def _split_positions(n: int, oos_start: str, train_end: str, h: int,
                     dates: Optional[pd.Index] = None) -> Tuple[int, int, str]:
    """返回 (训练样本上限 exclusive, OOS 样本起点, 切分说明)。

    训练样本 t 必须满足 t+h <= split-1（标签完全落在训练区间内），
    OOS 样本 t >= split；两者之间天然空出 h 天，杜绝标签跨越切分点。
    """
    if dates is not None and oos_start:
        split = int(dates.searchsorted(pd.Timestamp(oos_start)))
        how = f"oos_start={oos_start}"
    elif dates is not None and train_end:
        split = int(dates.searchsorted(pd.Timestamp(train_end))) + 1
        how = f"train_end={train_end}"
    else:
        split = int(n * 0.8)
        how = "自动 80/20"
    split = max(h + 30, min(split, n - 20))  # 保证两边都有足够样本
    train_hi = split - h                      # 训练样本位置 [0, train_hi)
    return int(train_hi), int(split), how


def _make_model(
    num_leaves: int, learning_rate: float, n_estimators: int, max_depth: int,
    min_child_samples: int, subsample: float, colsample_bytree: float,
    reg_lambda: float, reg_alpha: float, random_state: int,
):
    """构造 LightGBM 回归器（延迟 import，便于未安装时给出清晰提示）。"""
    try:
        import lightgbm as lgb
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "Alpha158+LightGBM 基线需要 lightgbm，请安装：python -m pip install lightgbm"
        ) from e
    return lgb.LGBMRegressor(
        objective="regression",
        num_leaves=num_leaves,
        learning_rate=learning_rate,
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_child_samples=min_child_samples,
        subsample=subsample,
        subsample_freq=1 if subsample < 1.0 else 0,
        colsample_bytree=colsample_bytree,
        reg_lambda=reg_lambda,
        reg_alpha=reg_alpha,
        random_state=random_state,
        n_jobs=-1,
        verbosity=-1,
    )


def _importance(model, feature_names: List[str], top_n: int = 10) -> List[dict]:
    imp = np.asarray(model.feature_importances_, dtype=float)
    order = np.argsort(-imp)[:top_n]
    return [
        {"factor": feature_names[i], "importance": int(imp[i])}
        for i in order if imp[i] > 0
    ]


# ---------------------------------------------------------------------------
# 单标的：时序口径
# ---------------------------------------------------------------------------
def run_single_lgbm(
    data_file: str,
    target_horizon: int = 5,
    max_backtrack_days: int = 60,
    train_end: str = "",
    oos_start: str = "",
    rank_ic: bool = False,
    ic_period: int = 20,
    num_leaves: int = 31,
    learning_rate: float = 0.05,
    n_estimators: int = 200,
    max_depth: int = -1,
    min_child_samples: int = 20,
    subsample: float = 1.0,
    colsample_bytree: float = 1.0,
    reg_lambda: float = 0.0,
    reg_alpha: float = 0.0,
    random_state: int = 0,
    save_dir: str = "./out/single_asset",
) -> dict:
    """单标的 Alpha158+LightGBM：样本外时序 IC，与因子挖掘同口径。"""
    from single_asset.data import read_frame

    raw = read_frame(data_file)
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    rename = {"datetime": "date", "time": "date", "price": "close", "vol": "volume", "v": "volume"}
    raw = raw.rename(columns={c: rename.get(c, c) for c in raw.columns})
    need = {"open", "high", "low", "close", "volume"}
    missing = need - set(raw.columns)
    if missing:
        raise ValueError(f"Alpha158+LightGBM 缺少必要列: {missing}")
    if "date" in raw.columns:
        raw = raw.set_index("date")
    raw.index = pd.to_datetime(raw.index)
    raw = raw.sort_index().dropna(subset=["open", "high", "low", "close", "volume"])

    facs = compute_alpha158(raw, windows=WINDOWS)
    X = pd.DataFrame(facs)                       # [T, 158]，index=日期
    feature_names = list(X.columns)
    close = raw["close"].astype(float)
    n = len(raw)
    y = (close.shift(-target_horizon) / close - 1.0).to_numpy(dtype=float)

    # 有效样本：因子成熟（跳过回看窗口）+ 标签有限
    valid = (np.arange(n) >= max_backtrack_days) & np.isfinite(y)
    Xv = X.iloc[valid].reset_index(drop=True)
    yv = y[valid]
    dates_v = pd.Index(raw.index[valid])
    nv = len(yv)

    train_hi, split, how = _split_positions(nv, oos_start, train_end, target_horizon, dates_v)
    if train_hi < 50 or nv - split < 20:
        raise ValueError(
            f"有效样本不足：总 {nv}，训练 {train_hi}，样本外 {nv - split}。"
            f"请增大数据或减小 target_horizon/max_backtrack_days。"
        )

    X_train, y_train = Xv.iloc[:train_hi], yv[:train_hi]
    X_oos, y_oos = Xv.iloc[split:], yv[split:]

    model = _make_model(
        num_leaves, learning_rate, n_estimators, max_depth, min_child_samples,
        subsample, colsample_bytree, reg_lambda, reg_alpha, random_state,
    )
    model.fit(X_train, y_train)
    pred_train = model.predict(X_train)
    pred_oos = model.predict(X_oos)

    train_ic = _timeseries_ic(pred_train, y_train, rank_ic)
    oos_ic = _timeseries_ic(pred_oos, y_oos, rank_ic)
    oos_rank_ic = _timeseries_ic(pred_oos, y_oos, True)
    oos_icir = _icir(pred_oos, y_oos, rank_ic, ic_period)
    tstat = newey_west_tstat(
        torch.as_tensor(oos_ic_series(pred_oos, y_oos, ic_period), dtype=torch.float64)
    )

    # 用样本外预测作信号、样本外真实收益作 ret，落盘与回测页同口径的收益/回撤。
    from single_asset.trade_metrics import signal_to_metrics
    trade_metrics = signal_to_metrics(np.asarray(pred_oos).reshape(-1), np.asarray(y_oos).reshape(-1))

    result = {
        "method": "alpha158_lgbm",
        "model": "LightGBM",
        "mode": "single",
        "target_horizon": target_horizon,
        "n_features": len(feature_names),
        "n_train": int(train_hi),
        "n_oos": int(nv - split),
        "split": how,
        "train_ic": round(float(train_ic), 6),
        "oos_ic": round(float(oos_ic), 6),
        "oos_rank_ic": round(float(oos_rank_ic), 6),
        "oos_icir": round(float(oos_icir), 6),
        "oos_nw_t": round(float(tstat), 4),
        "trade_metrics": trade_metrics,
        "top_features": _importance(model, feature_names),
        "lgbm_params": {
            "num_leaves": num_leaves, "learning_rate": learning_rate,
            "n_estimators": n_estimators, "max_depth": max_depth,
            "min_child_samples": min_child_samples, "subsample": subsample,
            "colsample_bytree": colsample_bytree, "reg_lambda": reg_lambda,
            "reg_alpha": reg_alpha, "random_state": random_state,
        },
        "compare_note": (
            "与因子挖掘同目标(close[t+h]/close[t]-1)、同IC口径、严格时间隔离；"
            "可直接用 oos_ic / oos_rank_ic 与 GP/RL/LLM 的样本外 IC 对比。"
        ),
    }
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "alpha158_lgbm_single.json")
    with open(path, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    result["result_path"] = path
    return result


def oos_ic_series(pred, y, period: int = 20) -> List[float]:
    """样本外分段 IC 序列（不重叠），供 Newey-West t 用。"""
    p = np.asarray(pred, dtype=float).reshape(-1)
    yy = np.asarray(y, dtype=float).reshape(-1)
    out = []
    for s in range(0, p.size, period):
        out.append(_corr(p[s:s + period], yy[s:s + period], rank_ic=False))
    return out


# ---------------------------------------------------------------------------
# 横截面：long 面板口径
# ---------------------------------------------------------------------------
def run_cross_lgbm(
    data_file: str,
    target_horizon: int = 5,
    windows: Optional[List[int]] = None,
    min_stocks: int = 5,
    train_end: str = "",
    oos_start: str = "",
    rank_ic: bool = False,
    num_leaves: int = 31,
    learning_rate: float = 0.05,
    n_estimators: int = 200,
    max_depth: int = -1,
    min_child_samples: int = 20,
    subsample: float = 1.0,
    colsample_bytree: float = 1.0,
    reg_lambda: float = 0.0,
    reg_alpha: float = 0.0,
    random_state: int = 0,
    save_dir: str = "./out/single_asset",
) -> dict:
    """横截面 Alpha158+LightGBM：样本外每日横截面 IC 再对时间平均。"""
    from single_asset.alpha158 import _read_panel

    np.seterr(invalid="ignore", divide="ignore")
    panel = _read_panel(data_file)
    # 逐标的算因子 -> {factor: DataFrame[date, instrument]}
    factor_frames: Dict[str, Dict[str, pd.Series]] = {}
    for inst, g in panel.groupby("instrument"):
        g = g.set_index("date")
        for name, s in compute_alpha158(g, windows=windows).items():
            factor_frames.setdefault(name, {})[inst] = s
    factors = {k: pd.DataFrame(v).sort_index() for k, v in factor_frames.items()}
    feature_names = list(factors.keys())

    close_w = panel.pivot(index="date", columns="instrument", values="close").sort_index()
    target = close_w.shift(-target_horizon) / close_w - 1.0
    dates = close_w.index

    # 组装长表：index=(date, instrument)，列=158 因子；标签 y
    X_all = pd.DataFrame({name: f.stack() for name, f in factors.items()})
    y_all = target.stack().rename("y")
    X_all = X_all.reindex(y_all.index)
    valid = np.isfinite(y_all.to_numpy())
    X_all, y_all = X_all.iloc[valid], y_all.iloc[valid]
    date_level = X_all.index.get_level_values(0)

    train_dates, oos_dates, how = _split_positions(
        len(dates), oos_start, train_end, target_horizon, dates
    )
    # 用日期位置切分样本（训练标签不越过训练期）
    cut_date = dates[train_dates - 1] if train_dates > 0 else dates[0]
    oos_date0 = dates[oos_dates]
    tr_mask = date_level <= cut_date
    oos_mask = date_level >= oos_date0
    X_train, y_train = X_all[tr_mask], y_all[tr_mask]
    X_oos, y_oos = X_all[oos_mask], y_all[oos_mask]

    if len(X_train) < 200 or len(X_oos) < 100:
        raise ValueError(
            f"有效样本不足：训练 {len(X_train)}，样本外 {len(X_oos)}。"
            f"请增大面板数据（更多标的/更长历史）或减小 target_horizon。"
        )

    model = _make_model(
        num_leaves, learning_rate, n_estimators, max_depth, min_child_samples,
        subsample, colsample_bytree, reg_lambda, reg_alpha, random_state,
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_oos)

    oos_df = pd.DataFrame({"pred": pred, "y": y_oos.to_numpy()}, index=X_oos.index)
    daily_ic: List[float] = []
    for d, g in oos_df.groupby(level=0):
        if len(g) >= min_stocks:
            daily_ic.append(_corr(g["pred"].to_numpy(), g["y"].to_numpy(), rank_ic))
    daily_ic = np.asarray(daily_ic, dtype=float)
    if daily_ic.size == 0:
        raise ValueError("样本外没有任何满足最少标的数的交易日。")
    ic_mean = float(np.mean(daily_ic))
    ic_std = float(np.std(daily_ic))
    icir = ic_mean / ic_std if ic_std > EPS else 0.0
    tstat = newey_west_tstat(torch.as_tensor(daily_ic, dtype=torch.float64))

    # 与 single 模式、挖掘方法 cross 口径一致：样本外预测当信号、未来收益当 ret，
    # 走同一套 signal_to_metrics 拍平口径落盘真实收益/回撤（旧产物无此字段）。
    from single_asset.trade_metrics import signal_to_metrics
    trade_metrics = signal_to_metrics(
        oos_df["pred"].to_numpy(dtype=float),
        oos_df["y"].to_numpy(dtype=float),
    )

    result = {
        "method": "alpha158_lgbm",
        "model": "LightGBM",
        "mode": "cross",
        "target_horizon": target_horizon,
        "n_features": len(feature_names),
        "n_days": int(len(dates)),
        "n_instruments": int(close_w.shape[1]),
        "n_train_samples": int(len(X_train)),
        "n_oos_samples": int(len(X_oos)),
        "n_oos_days": int(daily_ic.size),
        "split": how,
        "oos_ic": round(ic_mean, 6),
        "oos_ic_std": round(ic_std, 6),
        "oos_icir": round(icir, 6),
        "oos_nw_t": round(float(tstat), 4),
        "trade_metrics": trade_metrics,
        "top_features": _importance(model, feature_names),
        "lgbm_params": {
            "num_leaves": num_leaves, "learning_rate": learning_rate,
            "n_estimators": n_estimators, "max_depth": max_depth,
            "min_child_samples": min_child_samples, "subsample": subsample,
            "colsample_bytree": colsample_bytree, "reg_lambda": reg_lambda,
            "reg_alpha": reg_alpha, "random_state": random_state,
        },
        "compare_note": (
            "横截面口径与 alpha158 --mode cross / 原版 Qlib 一致："
            "每日横截面 IC 再对时间平均，可与横截面挖掘方法的 IC 对比。"
        ),
    }
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "alpha158_lgbm_cross.json")
    with open(path, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    result["result_path"] = path
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Alpha158 + LightGBM 监督学习基线（单标的时序 / 横截面）")
    p.add_argument("--mode", choices=["single", "cross"], default="single")
    p.add_argument("--data", required=True, help="单标的 CSV/Parquet 或横截面 long 面板 CSV")
    p.add_argument("--target_horizon", type=int, default=5)
    p.add_argument("--max_backtrack_days", type=int, default=60, help="单标的：跳过因子未成熟的前 N 天")
    p.add_argument("--train_end", default="")
    p.add_argument("--oos_start", default="")
    p.add_argument("--rank_ic", action="store_true")
    p.add_argument("--ic_period", type=int, default=20, help="单标的：ICIR/分段 IC 的窗口")
    p.add_argument("--min_stocks", type=int, default=5, help="横截面：每日最少有效标的数")
    # LightGBM 超参（全部可在前端配置）
    p.add_argument("--num_leaves", type=int, default=31)
    p.add_argument("--learning_rate", type=float, default=0.05)
    p.add_argument("--n_estimators", type=int, default=200)
    p.add_argument("--max_depth", type=int, default=-1)
    p.add_argument("--min_child_samples", type=int, default=20)
    p.add_argument("--subsample", type=float, default=1.0)
    p.add_argument("--colsample_bytree", type=float, default=1.0)
    p.add_argument("--reg_lambda", type=float, default=0.0)
    p.add_argument("--reg_alpha", type=float, default=0.0)
    p.add_argument("--random_state", type=int, default=0)
    p.add_argument("--save_dir", default="./out/single_asset")
    return p


def main(argv=None) -> dict:
    a = build_parser().parse_args(argv)
    t0 = time.time()
    common = dict(
        data_file=a.data, target_horizon=a.target_horizon,
        train_end=a.train_end, oos_start=a.oos_start, rank_ic=a.rank_ic,
        num_leaves=a.num_leaves, learning_rate=a.learning_rate,
        n_estimators=a.n_estimators, max_depth=a.max_depth,
        min_child_samples=a.min_child_samples, subsample=a.subsample,
        colsample_bytree=a.colsample_bytree, reg_lambda=a.reg_lambda,
        reg_alpha=a.reg_alpha, random_state=a.random_state, save_dir=a.save_dir,
    )
    if a.mode == "single":
        result = run_single_lgbm(
            **common, max_backtrack_days=a.max_backtrack_days, ic_period=a.ic_period,
        )
    else:
        result = run_cross_lgbm(**common, min_stocks=a.min_stocks)
    result["elapsed_sec"] = round(time.time() - t0, 2)
    print("[RESULT_JSON] " + json.dumps(result, ensure_ascii=False, default=str))
    return result


if __name__ == "__main__":
    main()
