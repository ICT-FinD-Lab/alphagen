"""
横截面面板数据容器（long 格式 -> [T, F, N] 张量）。

为什么单独一个文件：
    alphagen 的表达式引擎只依赖 StockData 的几个属性/方法：
        data.data[start:stop, feature_idx, :]  -> [days, stocks]
        data.max_backtrack_days / max_future_days / n_days / n_stocks / device
    横截面就是原生形态：N=标的数>1。单标的只是 N=1 的特例（SingleAssetData）。

输入格式（long 面板 CSV/Parquet）：
    date,instrument,open,high,low,close,volume[,vwap]
    每个 (date, instrument) 一行；日期对齐到统一交易日历，标的对齐到统一标的列表。
"""
from __future__ import annotations
from typing import List, Optional, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from alphagen.data.feature_type import FeatureType

from single_asset.data import read_frame, _normalize_columns, DEFAULT_FEATURES


class PanelData:
    """满足 StockData 接口的横截面面板容器（鸭子类型）。

    构造 [T, F, N] 张量：
        T = 交易日数（含回看/前视 buffer）
        F = 特征数（默认 6：OHLCV + VWAP）
        N = 标的数

    与 SingleAssetData 完全同构，只是最后一维 N>1，因此表达式/算子/RL 环境原样可用。

    Parameters
    ----------
    df : pd.DataFrame
        long 面板，必须含 date/instrument/open/high/low/close/volume。
    max_backtrack_days / max_future_days : int
        回看与前视 buffer；target=Ref(close,-h)/close-1 要求 future>=h。
    """
    def __init__(
        self,
        df: pd.DataFrame,
        features: Optional[Sequence[FeatureType]] = None,
        max_backtrack_days: int = 60,
        max_future_days: int = 30,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        df = df.copy()
        df.columns = [str(c).strip().lower() for c in df.columns]
        df = _normalize_columns(df)  # 归一化 OHLCV 列名、补 vwap
        if "date" not in df.columns or "instrument" not in df.columns:
            raise ValueError(
                "横截面模式需要 long 格式数据，含列: date,instrument,open,high,low,close,volume"
            )
        df["date"] = pd.to_datetime(df["date"])
        df["instrument"] = df["instrument"].astype(str)
        df = df.dropna(subset=["open", "high", "low", "close", "volume"])
        df = df.sort_values(["date", "instrument"])

        self._features: List[FeatureType] = list(features) if features is not None else DEFAULT_FEATURES
        self.max_backtrack_days = max_backtrack_days
        self.max_future_days = max_future_days
        self.device = device

        dates = pd.Index(sorted(df["date"].unique()))
        instrs = pd.Index(sorted(df["instrument"].unique()))
        self._dates = dates
        self._stock_ids = instrs
        T, N = len(dates), len(instrs)
        if T < 2 or N < 2:
            raise ValueError(f"横截面面板至少需要 2 个日期和 2 个标的；当前 T={T}, N={N}")

        di = dates.get_indexer(df["date"])
        si = instrs.get_indexer(df["instrument"])
        col_map = {
            FeatureType.OPEN: "open", FeatureType.CLOSE: "close",
            FeatureType.HIGH: "high", FeatureType.LOW: "low",
            FeatureType.VOLUME: "volume", FeatureType.VWAP: "vwap",
            FeatureType.AMOUNT: "amount", FeatureType.RETURN: "return",
            FeatureType.TURNOVER_RATE: "turnover_rate", FeatureType.ADJ_CLOSE: "adj_close",
            FeatureType.TR: "tr",
        }
        # [T, F, N]，缺失 (date,instrument) 用 NaN；reindex 保证交易日历对齐
        arr = np.full((T, len(self._features), N), np.nan, dtype=np.float32)
        for fi, f in enumerate(self._features):
            arr[di, fi, si] = df[col_map[f]].to_numpy(dtype=np.float32)
        self.data = torch.as_tensor(arr, dtype=torch.float32, device=device)

        self.n_days = T - max_backtrack_days - max_future_days
        if self.n_days <= 0:
            raise ValueError(
                f"面板太短: {T} 个交易日，backtrack={max_backtrack_days}, "
                f"future={max_future_days}；请增大数据或减小窗口。"
            )

    @property
    def n_stocks(self) -> int:
        return len(self._stock_ids)

    @property
    def n_features(self) -> int:
        return len(self._features)

    @property
    def stock_ids(self):
        return self._stock_ids

    @property
    def dates(self):
        return self._dates

    def __getitem__(self, slc: slice) -> "PanelData":
        """按有效交易日坐标切片，连同回看/前视 buffer 一起切（与 SingleAssetData 一致）。"""
        start = 0 if slc.start is None else int(slc.start)
        stop = self.n_days if slc.stop is None else int(slc.stop)
        start, stop = max(0, start), min(self.n_days, stop)
        lo, hi = start, min(self.data.shape[0], stop + self.max_backtrack_days + self.max_future_days)
        sub = self.data[lo:hi]
        out = object.__new__(PanelData)
        out.data = sub
        out._features = self._features
        out._dates = self._dates[lo:hi]
        out._stock_ids = self._stock_ids
        out.max_backtrack_days = self.max_backtrack_days
        out.max_future_days = self.max_future_days
        out.device = self.device
        out.n_days = sub.shape[0] - self.max_backtrack_days - self.max_future_days
        return out


def load_panel(
    path: str | Path,
    max_backtrack_days: int = 60,
    max_future_days: int = 30,
    device: torch.device = torch.device("cpu"),
) -> PanelData:
    """从 long 面板 CSV/Parquet 读取横截面数据（按扩展名自动识别）。"""
    return PanelData(
        read_frame(path),
        max_backtrack_days=max_backtrack_days,
        max_future_days=max_future_days,
        device=device,
    )
