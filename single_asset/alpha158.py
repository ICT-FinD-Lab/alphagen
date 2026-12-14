"""
Alpha158 基线方法 —— 同时支持【单标的时序】与【横截面】两种评价口径。

背景
----
Alpha158 是微软 Qlib 内置的经典手工因子集（见 qlib.contrib.data.loader.Alpha158DL），
共 158 个价量因子：9 个 K 线形态 + 4 个价格 + 145 个滚动因子（29 类 × 5 个窗口）。
它常作为「传统因子 vs 自动挖掘因子」的对比基线。

为什么不用 AlphaGen 表达式系统直接拼？
--------------------------------------
Alpha158 里有一批算子 AlphaGen 的表达式系统并不支持（Slope / Rsquare / Resi /
Quantile / IdxMax / IdxMin 等），因此这里用 pandas/numpy 直接把 158 个因子值算好，
再用 PrecomputedExpression（预计算表达式）包装成 Expression 接口，无缝接入本项目
已有的 TimeSeriesAlphaCalculator + MseAlphaPool —— 评价、入池、去冗余、组合权重
与 GP/LLM/RL 完全共用一套基础设施，保证对比公平。本模块现在作为 alpha158_lgbm
强基线的特征来源（不再作为独立挖掘方法暴露）。

两种口径
--------
1) 单标的 (--mode single)：一条 OHLCV 时间序列，把每天当样本，算「因子_t 与未来 h 日收益_t」
   的时序 IC / RankIC，并把因子组合进因子池。数据 = CSV/Parquet（同 single_asset.data）。
2) 横截面 (--mode cross)：long 格式面板数据（date,instrument,open,high,low,close,volume[,vwap]），
   每天对全部标的算一次横截面 IC，再对时间平均。这是 Qlib Alpha158 的原始口径。

运行示例
--------
    # 单标的（示例数据）
    python -m single_asset.alpha158 --mode single --data web/api/demo/demo_ohlcv.csv
    # 单标的（自己的 parquet）
    python -m single_asset.alpha158 --mode single --data btc_1d.parquet --target_horizon 5
    # 横截面（long 面板 CSV）
    python -m single_asset.alpha158 --mode cross --data panel.csv --target_horizon 5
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
from numpy.lib.stride_tricks import sliding_window_view

from alphagen.data.expression import Expression
from alphagen.data.feature_type import FeatureType

from single_asset.alpha158_official import (
    QLIB_WINDOWS as WINDOWS,          # 官方默认窗口，单一真相源
    QIBL_EPS as EPS,
    KBAR_FORMULAS,
    PRICE_FORMULAS,
    ROLLING_TEMPLATES,
    official_factor_names,
)

DEFAULT_FEATURES = list(FeatureType)  # OPEN, CLOSE, HIGH, LOW, VOLUME, VWAP


# ===========================================================================
# 一、因子计算工具（pandas/numpy）
# ===========================================================================
def _ref(s: pd.Series, d: int) -> pd.Series:
    return s.shift(d)


def _roll_apply(s: pd.Series, d: int, func) -> pd.Series:
    """滚动窗口逐窗计算（raw=True 传 numpy 数组，速度快）。"""
    return s.rolling(d, min_periods=d).apply(func, raw=True)


def _rolling_rank(s: pd.Series, d: int) -> pd.Series:
    """当前值在过去 d 天中的分位排名（0~1），对应 qlib 的 Rank($close,d)。"""
    def pct(w):
        if len(w) == 0 or not np.isfinite(w[-1]):
            return np.nan
        return float((w <= w[-1]).sum()) / float(len(w))
    return _roll_apply(s, d, pct)


def _sw1d(s: pd.Series, d: int) -> np.ndarray:
    """[T] -> [T-d+1, d] 的零拷贝滑动窗口视图（T<d 时返回空视图）。"""
    a = np.asarray(s, dtype=float)
    if a.shape[0] < d:
        return np.empty((0, d), dtype=float)
    return sliding_window_view(a, d)


# 说明：以下 5 个滚动算子是 Alpha158 的性能热点。原实现用 pandas rolling.apply
# 逐窗口回调（raw=True），5 个窗口 × 全序列 = 数千次 Python 回调。改用
# sliding_window_view 向量化后短窗口提速 17~54×，且已用单测证明与逐窗口
# 实现逐元素一致（含 NaN 窗口返回 NaN 的语义）。

def _rolling_slope(s: pd.Series, d: int) -> pd.Series:
    """过去 d 天收盘价对时间 t=0..d-1 的回归斜率（BETA）。"""
    t = np.arange(d, dtype=float)
    tc = t - t.mean()
    denom = float((tc ** 2).sum())
    w = _sw1d(s, d)
    ok = np.isfinite(w).all(axis=-1)
    slope = (tc * (w - w.mean(axis=-1, keepdims=True))).sum(axis=-1) / denom
    out = np.full(len(s), np.nan)
    out[d - 1:] = np.where(ok, slope, np.nan)
    return pd.Series(out, index=s.index)


def _rolling_rsquare(s: pd.Series, d: int) -> pd.Series:
    """过去 d 天线性回归的 R²（RSQR）。"""
    t = np.arange(d, dtype=float)
    tc = t - t.mean()
    sst_t = float((tc ** 2).sum())
    w = _sw1d(s, d)
    ok = np.isfinite(w).all(axis=-1)
    wc = w - w.mean(axis=-1, keepdims=True)
    sst = (wc ** 2).sum(axis=-1)
    cov = (tc * wc).sum(axis=-1)
    r2 = (cov * cov) / (sst * sst_t)
    ok = ok & (sst >= EPS) & (sst_t >= EPS)
    out = np.full(len(s), np.nan)
    out[d - 1:] = np.where(ok, r2, np.nan)
    return pd.Series(out, index=s.index)


def _rolling_resi(s: pd.Series, d: int) -> pd.Series:
    """过去 d 天回归残差（最后一天实际值 - 拟合值），RESI。"""
    t = np.arange(d, dtype=float)
    tc = t - t.mean()
    denom = float((tc ** 2).sum())
    w = _sw1d(s, d)
    ok = np.isfinite(w).all(axis=-1)
    slope = (tc * (w - w.mean(axis=-1, keepdims=True))).sum(axis=-1) / denom
    intercept = w.mean(axis=-1) - slope * t.mean()
    resi = w[:, -1] - (intercept + slope * t[-1])
    out = np.full(len(s), np.nan)
    out[d - 1:] = np.where(ok, resi, np.nan)
    return pd.Series(out, index=s.index)


def _rolling_idxmax(s: pd.Series, d: int) -> pd.Series:
    """距过去 d 天最高点的天数 / d（IMAX，Aroon 指标）。"""
    w = _sw1d(s, d)
    ok = np.isfinite(w).all(axis=-1)
    idx = (d - 1 - np.argmax(w, axis=-1)) / float(d)
    out = np.full(len(s), np.nan)
    out[d - 1:] = np.where(ok, idx, np.nan)
    return pd.Series(out, index=s.index)


def _rolling_idxmin(s: pd.Series, d: int) -> pd.Series:
    """距过去 d 天最低点的天数 / d（IMIN）。"""
    w = _sw1d(s, d)
    ok = np.isfinite(w).all(axis=-1)
    idx = (d - 1 - np.argmin(w, axis=-1)) / float(d)
    out = np.full(len(s), np.nan)
    out[d - 1:] = np.where(ok, idx, np.nan)
    return pd.Series(out, index=s.index)


def compute_alpha158(df: pd.DataFrame, windows: Optional[List[int]] = None) -> Dict[str, pd.Series]:
    """
    计算 Alpha158 全部因子。

    Parameters
    ----------
    df : DataFrame
        index = 日期，列含 open/high/low/close/volume/vwap（大小写不敏感，vwap 可缺省）。
    windows : 滚动窗口列表，默认 [5,10,20,30,60]。

    Returns
    -------
    Dict[因子名 -> Series]，Series 的 index 与输入 df 完全对齐。
    """
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    rename = {"o": "open", "h": "high", "l": "low", "c": "close", "price": "close",
              "v": "volume", "vol": "volume", "datetime": "date", "time": "date"}
    df = df.rename(columns={c: rename.get(c, c) for c in df.columns})
    need = {"open", "high", "low", "close", "volume"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"Alpha158 缺少必要列: {missing}")
    if "vwap" not in df.columns:
        df["vwap"] = (df["high"] + df["low"] + df["close"]) / 3.0
    df = df.sort_index()

    op, cl, hi, lo, vo, vw = (df[c].astype(float) for c in
                              ["open", "close", "high", "low", "volume", "vwap"])
    ws = windows or WINDOWS
    out: Dict[str, pd.Series] = {}

    # ---- 1. K 线形态（9 个）----
    out["KMID"] = (cl - op) / op
    out["KLEN"] = (hi - lo) / op
    out["KMID2"] = (cl - op) / (hi - lo + EPS)
    out["KUP"] = (hi - np.maximum(op, cl)) / op
    out["KUP2"] = (hi - np.maximum(op, cl)) / (hi - lo + EPS)
    out["KLOW"] = (np.minimum(op, cl) - lo) / op
    out["KLOW2"] = (np.minimum(op, cl) - lo) / (hi - lo + EPS)
    out["KSFT"] = (2 * cl - hi - lo) / op
    out["KSFT2"] = (2 * cl - hi - lo) / (hi - lo + EPS)

    # ---- 2. 价格（4 个，windows=[0]）----
    out["OPEN0"] = op / cl
    out["HIGH0"] = hi / cl
    out["LOW0"] = lo / cl
    out["VWAP0"] = vw / cl

    # ---- 3. 滚动因子（29 类 × N 窗口）----
    for d in ws:
        # 价格类
        out[f"ROC{d}"] = _ref(cl, d) / cl
        out[f"MA{d}"] = cl.rolling(d, min_periods=d).mean() / cl
        out[f"STD{d}"] = cl.rolling(d, min_periods=d).std() / cl
        out[f"BETA{d}"] = _rolling_slope(cl, d) / cl
        out[f"RSQR{d}"] = _rolling_rsquare(cl, d)
        out[f"RESI{d}"] = _rolling_resi(cl, d) / cl
        out[f"MAX{d}"] = hi.rolling(d, min_periods=d).max() / cl
        out[f"MIN{d}"] = lo.rolling(d, min_periods=d).min() / cl
        out[f"QTLU{d}"] = cl.rolling(d, min_periods=d).quantile(0.8) / cl
        out[f"QTLD{d}"] = cl.rolling(d, min_periods=d).quantile(0.2) / cl
        out[f"RANK{d}"] = _rolling_rank(cl, d)
        out[f"RSV{d}"] = (cl - lo.rolling(d, min_periods=d).min()) / (
            hi.rolling(d, min_periods=d).max() - lo.rolling(d, min_periods=d).min() + EPS)
        out[f"IMAX{d}"] = _rolling_idxmax(hi, d)
        out[f"IMIN{d}"] = _rolling_idxmin(lo, d)
        out[f"IMXD{d}"] = (_rolling_idxmax(hi, d) - _rolling_idxmin(lo, d))

        # 价量相关类
        logv = np.log(vo + 1.0)
        out[f"CORR{d}"] = cl.rolling(d, min_periods=d).corr(logv)
        ret = cl / _ref(cl, 1)
        vchg = np.log(vo / _ref(vo, 1) + 1.0)
        out[f"CORD{d}"] = ret.rolling(d, min_periods=d).corr(vchg)
        up = (cl > _ref(cl, 1)).astype(float)
        down = (cl < _ref(cl, 1)).astype(float)
        out[f"CNTP{d}"] = up.rolling(d, min_periods=d).mean()
        out[f"CNTN{d}"] = down.rolling(d, min_periods=d).mean()
        out[f"CNTD{d}"] = out[f"CNTP{d}"] - out[f"CNTN{d}"]

        dcl = (cl - _ref(cl, 1)).abs()
        gain = np.maximum(cl - _ref(cl, 1), 0.0)
        loss = np.maximum(_ref(cl, 1) - cl, 0.0)
        den = dcl.rolling(d, min_periods=d).sum() + EPS
        out[f"SUMP{d}"] = gain.rolling(d, min_periods=d).sum() / den
        out[f"SUMN{d}"] = loss.rolling(d, min_periods=d).sum() / den
        out[f"SUMD{d}"] = out[f"SUMP{d}"] - out[f"SUMN{d}"]

        # 成交量类
        out[f"VMA{d}"] = vo.rolling(d, min_periods=d).mean() / (vo + EPS)
        out[f"VSTD{d}"] = vo.rolling(d, min_periods=d).std() / (vo + EPS)
        wv = (ret - 1.0).abs() * vo
        out[f"WVMA{d}"] = wv.rolling(d, min_periods=d).std() / (wv.rolling(d, min_periods=d).mean() + EPS)
        dvo = (vo - _ref(vo, 1)).abs()
        vg = np.maximum(vo - _ref(vo, 1), 0.0)
        vl = np.maximum(_ref(vo, 1) - vo, 0.0)
        vden = dvo.rolling(d, min_periods=d).sum() + EPS
        out[f"VSUMP{d}"] = vg.rolling(d, min_periods=d).sum() / vden
        out[f"VSUMN{d}"] = vl.rolling(d, min_periods=d).sum() / vden
        out[f"VSUMD{d}"] = out[f"VSUMP{d}"] - out[f"VSUMN{d}"]

    # 与 Qlib 官方 Alpha158DL 公式定义自检：因子名集合必须完全一致。
    # 若官方新增/改名因子，这里会立刻暴露，避免静默漂移。
    expected = set(official_factor_names(ws))
    if set(out) != expected:
        raise RuntimeError(
            "Alpha158 计算内核与 Qlib 官方公式定义不一致："
            f"缺少 {sorted(expected - set(out))}，多出 {sorted(set(out) - expected)}"
        )
    return out


# ===========================================================================
# 二、预计算表达式（把因子值伪装成 Expression，接入现有评价体系）
# ===========================================================================
class PrecomputedExpression(Expression):
    """包装一个已算好的 [days, stocks] 因子张量，实现 Expression 接口。"""

    def __init__(self, name: str, values: torch.Tensor) -> None:
        self.name = name
        self.values = values

    def evaluate(self, data=None, period: slice = slice(0, 1)) -> torch.Tensor:
        return self.values

    @property
    def is_featured(self) -> bool:
        return True

    def __str__(self) -> str:
        return f"Alpha158_{self.name}"


# ===========================================================================
# 三、单标的时序评价（复用 TimeSeriesAlphaCalculator + MseAlphaPool）
# ===========================================================================
def _df_from_single(data) -> pd.DataFrame:
    """从 SingleAssetData 还原出与 data._dates 对齐的 DataFrame（含回看 buffer）。"""
    arr = data.data[:, :, 0].detach().cpu().numpy()  # [T, F]
    cols = [f.name.lower() for f in DEFAULT_FEATURES]
    return pd.DataFrame(arr, columns=cols, index=pd.Index(data._dates))


def run_single(
    data_file: str,
    target_horizon: int = 5,
    pool_capacity: int = 10,
    l1_alpha: float = 5e-3,
    ic_lower_bound: float = 0.0,
    max_backtrack_days: int = 60,
    train_end: str = "",
    oos_start: str = "",
    rank_ic: bool = False,
    device: str = "cpu",
    top_k_candidates: int = 40,
    save_dir: str = "./out/single_asset",
) -> dict:
    """单标的 Alpha158：时序 IC 评价 + 因子池组合。"""
    from single_asset.data import load_data
    from single_asset.calculator import TimeSeriesAlphaCalculator
    from alphagen.data.expression import Feature, Ref
    from alphagen.models.linear_alpha_pool import MseAlphaPool, MeanStdAlphaPool

    dev = torch.device(device)
    max_future = max(30, target_horizon + 5)
    data_all = load_data(data_file, max_backtrack_days=max_backtrack_days,
                         max_future_days=max_future, device=dev)
    dates = data_all.dates

    def subset(d0, d1):
        s = int(dates.searchsorted(d0)) if d0 else 0
        e = int(dates.searchsorted(d1)) if d1 else data_all.n_days
        return data_all[s:e], s

    if train_end or oos_start:
        tr, s_tr = subset(train_end or None, oos_start or None)
        te, s_te = subset(oos_start or None, None)
        if tr.n_days < 20 or te.n_days < 5:
            cut = int(data_all.n_days * 0.8)
            tr, s_tr, te, s_te = data_all[:cut], 0, data_all[cut:], cut
    else:
        cut = int(data_all.n_days * 0.8)
        tr, s_tr, te, s_te = data_all[:cut], 0, data_all[cut:], cut

    # 在完整时间轴上算因子，再截取训练/样本外的有效区间
    full_df = _df_from_single(data_all)
    fac_all = compute_alpha158(full_df)
    off = max_backtrack_days

    def exprs_for(start_eff: int, n_days: int):
        lo = start_eff + off
        hi = min(lo + n_days, len(next(iter(fac_all.values()))))
        return {k: PrecomputedExpression(k, torch.as_tensor(
            v.iloc[lo:hi].to_numpy(dtype=np.float64).copy(), dtype=torch.float64, device=dev
        ).reshape(-1, 1)) for k, v in fac_all.items()}

    close = Feature(FeatureType.CLOSE)
    target = Ref(close, -target_horizon) / close - 1.0
    calc_train = TimeSeriesAlphaCalculator(tr, target=target, rank_ic=rank_ic)
    calc_oos = TimeSeriesAlphaCalculator(te, target=target, rank_ic=rank_ic)

    train_exprs = exprs_for(s_tr, tr.n_days)
    # 单因子 IC 排序
    scored: List[Tuple[str, float, float]] = []
    for name, ex in train_exprs.items():
        try:
            ic = calc_train.calc_single_IC_ret(ex)
            ric = calc_train.calc_single_rIC_ret(ex)
        except Exception:
            continue
        if np.isfinite(ic) and np.isfinite(ric):
            scored.append((name, abs(ic), ic))
    scored.sort(key=lambda x: -x[1])

    pool = MseAlphaPool(
        capacity=pool_capacity, calculator=calc_train,
        ic_lower_bound=(ic_lower_bound if ic_lower_bound > 0 else None),
        l1_alpha=l1_alpha, device=dev,
    )
    for name, _, _ in scored[:max(1, top_k_candidates)]:
        try:
            pool.try_new_expr(train_exprs[name])
        except Exception:
            continue

    # 样本外用同名因子（按样本外区间重算张量）
    oos_exprs = exprs_for(s_te, te.n_days)
    for i, e in enumerate(pool.exprs[:pool.size]):
        if e is not None and isinstance(e, PrecomputedExpression):
            pool.exprs[i] = oos_exprs.get(e.name, e)
    oos_ic, oos_ric = calc_oos.calc_pool_all_ret(pool.exprs[:pool.size], pool.weights)

    result = {
        "method": "alpha158",
        "mode": "single",
        "n_factors": len(fac_all),
        "n_eval": len(scored),
        "pool_size": pool.size,
        "best_ic_ret": round(float(pool.best_ic_ret), 6),
        "oos_ic": round(float(oos_ic), 6),
        "oos_rank_ic": round(float(oos_ric), 6),
        "top_single_factors": [
            {"name": n, "abs_ic": round(float(a), 6), "ic": round(float(c), 6)}
            for n, a, c in scored[:10]
        ],
        "pool": pool.to_json_dict(),
    }
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "alpha158_pool.json")
    with open(path, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    result["pool_path"] = path
    return result


# ===========================================================================
# 四、横截面评价（long 面板数据，按天算横截面 IC 再平均）
# ===========================================================================
def _read_panel(path: str) -> pd.DataFrame:
    from single_asset.data import read_frame
    df = read_frame(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "instrument" not in df.columns:
        raise ValueError("横截面模式需要 long 格式数据，含列: date,instrument,open,high,low,close,volume")
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["date", "instrument"])


def run_cross(
    data_file: str,
    target_horizon: int = 5,
    windows: Optional[List[int]] = None,
    min_stocks: int = 5,
    top_k: int = 10,
    save_dir: str = "./out/single_asset",
) -> dict:
    """横截面 Alpha158：每天算横截面 IC，再对时间平均。"""
    # 早期滚动窗口可能样本不足，np.std/corr 会产生无害的除零警告，统一抑制
    np.seterr(invalid="ignore", divide="ignore")
    panel = _read_panel(data_file)
    # 逐标的算因子，拼成 {factor: DataFrame[date, instrument]}
    factor_frames: Dict[str, pd.DataFrame] = {}
    for inst, g in panel.groupby("instrument"):
        g = g.set_index("date")
        facs = compute_alpha158(g, windows=windows)
        for name, s in facs.items():
            factor_frames.setdefault(name, {})[inst] = s
    factors = {k: pd.DataFrame(v).sort_index() for k, v in factor_frames.items()}

    # 目标：未来 h 日收益（按标的）
    close_w = panel.pivot(index="date", columns="instrument", values="close").sort_index()
    target = close_w.shift(-target_horizon) / close_w - 1.0
    common_dates = close_w.index

    scored: List[Tuple[str, float, float, int]] = []
    for name, f in factors.items():
        f = f.reindex(index=common_dates, columns=close_w.columns)
        ics: List[float] = []
        for t in common_dates:
            a = f.loc[t].to_numpy(dtype=float)
            b = target.loc[t].to_numpy(dtype=float)
            m = np.isfinite(a) & np.isfinite(b)
            if int(m.sum()) < min_stocks:
                continue
            aa, bb = a[m], b[m]
            with np.errstate(invalid="ignore", divide="ignore"):
                if np.std(aa) < EPS or np.std(bb) < EPS:
                    continue
                r = float(np.corrcoef(aa, bb)[0, 1])
            if np.isfinite(r):
                ics.append(r)
        if len(ics) >= 5:
            arr = np.asarray(ics)
            scored.append((name, float(arr.mean()), float(np.std(arr)), len(ics)))
    scored.sort(key=lambda x: -abs(x[1]))

    # 用 Top-K 因子等权组合，算组合横截面 IC
    top_names = [n for n, _, _, _ in scored[:top_k]]
    combo_ic = None
    if top_names:
        daily: List[float] = []
        for t in common_dates:
            zs = []
            for n in top_names:
                v = factors[n].reindex(index=common_dates, columns=close_w.columns).loc[t].to_numpy(float)
                if np.std(v[np.isfinite(v)]) > EPS:
                    z = (v - np.nanmean(v)) / (np.nanstd(v) + EPS)
                else:
                    z = np.zeros_like(v)
                zs.append(z)
            sig = np.nanmean(np.stack(zs), axis=0)
            b = target.loc[t].to_numpy(float)
            m = np.isfinite(sig) & np.isfinite(b)
            if int(m.sum()) >= min_stocks and np.std(sig[m]) > EPS and np.std(b[m]) > EPS:
                r = float(np.corrcoef(sig[m], b[m])[0, 1])
                if np.isfinite(r):
                    daily.append(r)
        combo_ic = float(np.mean(daily)) if daily else None

    result = {
        "method": "alpha158",
        "mode": "cross",
        "n_factors": len(factors),
        "n_days": int(len(common_dates)),
        "n_instruments": int(close_w.shape[1]),
        "top_k": top_k,
        "combo_cross_ic": round(combo_ic, 6) if combo_ic is not None else None,
        "top_single_factors": [
            {"name": n, "ic": round(ic, 6), "ic_std": round(sd, 6), "n_periods": cnt}
            for n, ic, sd, cnt in scored[:10]
        ],
    }
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "alpha158_cross.json")
    with open(path, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    result["result_path"] = path
    return result


# ===========================================================================
# 五、CLI
# ===========================================================================
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Alpha158 基线（单标的时序 / 横截面）")
    p.add_argument("--mode", choices=["single", "cross"], default="single")
    p.add_argument("--data", required=True, help="单标的 CSV/Parquet 或横截面 long 面板 CSV")
    p.add_argument("--target_horizon", type=int, default=5)
    p.add_argument("--pool_capacity", type=int, default=10)
    p.add_argument("--l1_alpha", type=float, default=5e-3)
    p.add_argument("--ic_lower_bound", type=float, default=0.0)
    p.add_argument("--max_backtrack_days", type=int, default=60)
    p.add_argument("--train_end", default="")
    p.add_argument("--oos_start", default="")
    p.add_argument("--rank_ic", action="store_true")
    p.add_argument("--min_stocks", type=int, default=5, help="横截面：每日最少有效标的数")
    p.add_argument("--top_k", type=int, default=10, help="横截面：组合因子数")
    p.add_argument("--device", default="cpu")
    p.add_argument("--save_dir", default="./out/single_asset")
    return p


def main(argv=None) -> dict:
    args = build_parser().parse_args(argv)
    t0 = time.time()
    if args.mode == "single":
        result = run_single(
            data_file=args.data, target_horizon=args.target_horizon,
            pool_capacity=args.pool_capacity, l1_alpha=args.l1_alpha,
            ic_lower_bound=args.ic_lower_bound, max_backtrack_days=args.max_backtrack_days,
            train_end=args.train_end, oos_start=args.oos_start,
            rank_ic=args.rank_ic, device=args.device, save_dir=args.save_dir,
        )
    else:
        result = run_cross(
            data_file=args.data, target_horizon=args.target_horizon,
            min_stocks=args.min_stocks, top_k=args.top_k, save_dir=args.save_dir,
        )
    result["elapsed_sec"] = round(time.time() - t0, 2)
    print("[RESULT_JSON] " + json.dumps(result, ensure_ascii=False, default=str))
    return result


if __name__ == "__main__":
    main()
