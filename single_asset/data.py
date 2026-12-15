"""
单标的数据容器（鸭子类型适配 StockData）。

为什么要这个文件：
    alphagen 的表达式引擎只依赖 StockData 的几个属性/方法：
        data.data[start:stop, feature_idx, :]  -> [days, stocks] 的张量
        data.max_backtrack_days / max_future_days / n_days / n_stocks / device
    只要提供同名接口，expression.py / operator 全部原样可用，无需改源码。

单标的做法：
    把“股票数”维度固定为 1，data.data 形状 = [天数, 6, 1]。
    不再依赖 Qlib / baostock，直接吃一份 OHLCV 的 CSV/DataFrame。
"""
from __future__ import annotations
from typing import List, Optional, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from alphagen.data.feature_type import FeatureType  # 项目唯一真相源


DEFAULT_FEATURES = list(FeatureType)  # [OPEN, CLOSE, HIGH, LOW, VOLUME, VWAP]

# 列名别名表（单一真相源）：data / panel_data / validate 三处共用，避免规则漂移。
COLUMN_ALIASES = {
    "date": "date", "datetime": "date", "time": "date", "timestamp": "date",
    "open": "open", "o": "open",
    "high": "high", "h": "high",
    "low": "low", "l": "low",
    "close": "close", "c": "close", "price": "close",
    "volume": "volume", "vol": "volume", "v": "volume",
    "vwap": "vwap",
    # 本轮新增字段别名（有真实列则用真实值，缺列时自动派生，见 _derive_fields）
    "amount": "amount", "amt": "amount", "turnover_value": "amount", "money": "amount",
    "return": "return", "returns": "return", "ret": "return", "pct_change": "return",
    "turnover_rate": "turnover_rate", "turnover": "turnover_rate",
    "turnrate": "turnover_rate", "turn": "turnover_rate",
    "adj_close": "adj_close", "adjusted_close": "adj_close",
    "adjclose": "adj_close", "adj": "adj_close",
    # 横截面标的列别名
    "instrument": "instrument", "symbol": "instrument", "ticker": "instrument",
    "code": "instrument", "asset": "instrument",
}
# 单标的与横截面都必需的 OHLCV 列（新增字段均为可选，缺列时派生）
REQUIRED_OHLCV = {"open", "high", "low", "close", "volume"}


def _derive_fields(df: pd.DataFrame) -> pd.DataFrame:
    """为新增的可选字段派生数值列：有真实列用真实值，缺列则按 OHLCV 派生。

    全部派生规则对现有纯 OHLCV 数据向后兼容——不会因为缺列而报错：
      - amount        : close × volume（成交额近似）
      - return        : close.pct_change()，首日填 0
      - turnover_rate : volume / volume.rolling(20).mean()（量比代理换手率）
      - adj_close     : 回退到 close（无复权因子时以前复权价近似）
    """
    if "amount" not in df.columns:
        df["amount"] = df["close"] * df["volume"]
    if "return" not in df.columns:
        df["return"] = df["close"].pct_change().fillna(0.0)
    if "turnover_rate" not in df.columns:
        base = df["volume"].rolling(20, min_periods=1).mean().replace(0, np.nan)
        df["turnover_rate"] = (df["volume"] / base).fillna(0.0)
    if "adj_close" not in df.columns:
        df["adj_close"] = df["close"]
    # 派生列中出现 inf（如 close 前值为 0）一律置 0，避免污染因子
    for c in ("amount", "return", "turnover_rate", "adj_close"):
        df[c] = df[c].replace([np.inf, -np.inf], 0.0)
    return df


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """统一列名为小写，兼容常见别名，并派生新增字段。"""
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    df = df.rename(columns={c: COLUMN_ALIASES[c] for c in df.columns if c in COLUMN_ALIASES})
    missing = REQUIRED_OHLCV - set(df.columns)
    if missing:
        raise ValueError(f"CSV 缺少必要列: {missing}；现有列: {list(df.columns)}")
    # VWAP 缺失时用典型价近似（(H+L+C)/3），也可自行填真实成交额/成交量
    if "vwap" not in df.columns:
        df["vwap"] = (df["high"] + df["low"] + df["close"]) / 3.0
    # 新增 4 个可选字段：派生或保留真实列
    df = _derive_fields(df)
    return df


class SingleAssetData:
    """与原 StockData 接口兼容的单标的数据容器。

    Parameters
    ----------
    df : pd.DataFrame
        必须含 open/high/low/close/volume（列名大小写不敏感），索引为日期或含 date 列。
    features : list[FeatureType]
        要暴露给表达式的特征，默认全部 6 个。
    max_backtrack_days : int
        表达式可回看的历史天数上限（Ref(x, 20d)、Mean(x,20d) 等需要）。
    max_future_days : int
        可前视的天数上限。target 用 Ref(close,-20) 预测未来 20 日收益，
        因此该值必须 >= 20，否则评估时会抛 OutOfDataRangeError。
    device : torch.device
    """

    # 与 StockData.__getitem__ 之后切片用到的属性同名
    def __init__(
        self,
        df: pd.DataFrame,
        features: Optional[Sequence[FeatureType]] = None,
        max_backtrack_days: int = 60,
        max_future_days: int = 30,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        df = _normalize_columns(df)
        if "date" in df.columns:
            df = df.set_index("date")
        df = df.sort_index()
        # 丢掉无法使用的 NaN 行
        df = df.dropna(subset=["open", "high", "low", "close", "volume"])
        self._features: List[FeatureType] = list(features) if features is not None else DEFAULT_FEATURES

        self.max_backtrack_days = max_backtrack_days
        self.max_future_days = max_future_days
        self.device = device

        col_map = {
            FeatureType.OPEN: "open", FeatureType.CLOSE: "close",
            FeatureType.HIGH: "high", FeatureType.LOW: "low",
            FeatureType.VOLUME: "volume", FeatureType.VWAP: "vwap",
            FeatureType.AMOUNT: "amount", FeatureType.RETURN: "return",
            FeatureType.TURNOVER_RATE: "turnover_rate", FeatureType.ADJ_CLOSE: "adj_close",
        }
        arr = np.stack([df[col_map[f]].to_numpy(dtype=np.float32) for f in self._features], axis=1)
        # [T, F] -> [T, F, 1]（股票维固定为 1）
        tensor = torch.as_tensor(arr, dtype=torch.float32, device=device).unsqueeze(-1)
        self.data = tensor
        self._dates = pd.Index(df.index)
        self.n_days = tensor.shape[0] - max_backtrack_days - max_future_days
        if self.n_days <= 0:
            raise ValueError(
                f"数据太短: {tensor.shape[0]} 行，backtrack={max_backtrack_days}, "
                f"future={max_future_days}；请增大数据量或减小回看/前视窗口。"
            )

    @property
    def n_stocks(self) -> int:
        return 1

    @property
    def n_features(self) -> int:
        return len(self._features)

    @property
    def stock_ids(self):
        return pd.Index(["SINGLE"])

    @property
    def dates(self):
        return self._dates

    def __getitem__(self, slc: slice) -> "SingleAssetData":
        """支持 data[start:stop] 的时间切片，接口与 StockData 对齐。"""
        start = 0 if slc.start is None else int(slc.start)
        stop = self.n_days if slc.stop is None else int(slc.stop)
        start = max(0, start)
        stop = min(self.n_days, stop)
        # 连同回看/前视 buffer 一起切
        lo = max(0, start)
        hi = min(self.data.shape[0], stop + self.max_backtrack_days + self.max_future_days)
        sub = self.data[lo:hi]
        out = object.__new__(SingleAssetData)
        out.data = sub
        out._features = self._features
        out.max_backtrack_days = self.max_backtrack_days
        out.max_future_days = self.max_future_days
        out.device = self.device
        out._dates = self._dates[lo:hi]
        out.n_days = sub.shape[0] - self.max_backtrack_days - self.max_future_days
        return out

    def to_dataframe(self, values: torch.Tensor) -> pd.DataFrame:
        """把 [n_days, 1] 的因子/信号张量转回带日期索引的 DataFrame，便于绘图/回测。"""
        v = values.detach().cpu().numpy()
        if v.ndim == 1:
            v = v[:, None]
        idx = self._dates[self.max_backtrack_days: self.max_backtrack_days + self.n_days]
        return pd.DataFrame(v, index=idx[: v.shape[0]], columns=[f"factor{i}" for i in range(v.shape[1])])


def read_frame(path: str | Path) -> pd.DataFrame:
    """按文件扩展名读取表格，支持 csv / csv.gz / parquet / pq / feather。

    - .csv / .csv.gz / .txt : pandas.read_csv
    - .parquet / .pq        : pandas.read_parquet（需要 pyarrow 或 fastparquet）
    - .feather / .ft        : pandas.read_feather（需要 pyarrow）
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"数据文件不存在: {path}")
    suffix = path.suffix.lower()
    if suffix == ".gz" and path.name.lower().endswith(".csv.gz"):
        return pd.read_csv(path)
    if suffix in {".csv", ".txt"}:
        return pd.read_csv(path)
    if suffix in {".parquet", ".pq"}:
        try:
            return pd.read_parquet(path)
        except ImportError as e:
            raise ImportError(
                "读取 parquet 需要 pyarrow 或 fastparquet，请先安装：pip install pyarrow"
            ) from e
    if suffix in {".feather", ".ft"}:
        try:
            return pd.read_feather(path)
        except ImportError as e:
            raise ImportError("读取 feather 需要 pyarrow，请先安装：pip install pyarrow") from e
    # 兜底：当作 CSV 尝试，失败则给出清晰提示
    try:
        return pd.read_csv(path)
    except Exception as e:
        raise ValueError(
            f"无法识别的数据格式 '{suffix}'，仅支持 csv/parquet/feather。"
            f"原始错误: {e}"
        ) from e


def load_data(
    path: str | Path,
    max_backtrack_days: int = 60,
    max_future_days: int = 30,
    device: torch.device = torch.device("cpu"),
) -> SingleAssetData:
    """从 CSV 或 Parquet 读取单标的数据（按扩展名自动识别）。

    文件需含 date/open/high/low/close/volume 列（大小写不敏感，见 _normalize_columns）；
    索引为日期或含 date 列均可。vwap 缺失时自动用典型价 (H+L+C)/3 补齐。

    数据源举例（存成 CSV/Parquet 均可）：
      - 股票/ETF（A股）: akshare  stock_zh_a_hist(symbol, adjust="hfq")
      - 股票/ETF（美股）: yfinance.download(ticker)
      - 期货（国内）: akshare futures_zh_daily_sina 等（需自行拼接连续合约）
      - 加密货币      : ccxt  exchange.fetch_ohlcv(symbol, timeframe)
    """
    return SingleAssetData(
        read_frame(path),
        max_backtrack_days=max_backtrack_days,
        max_future_days=max_future_days,
        device=device,
    )


def load_csv(
    path: str | Path,
    max_backtrack_days: int = 60,
    max_future_days: int = 30,
    device: torch.device = torch.device("cpu"),
) -> SingleAssetData:
    """向后兼容的别名；现在同样支持 parquet（按扩展名自动识别）。"""
    return load_data(path, max_backtrack_days, max_future_days, device)


def load_parquet(
    path: str | Path,
    max_backtrack_days: int = 60,
    max_future_days: int = 30,
    device: torch.device = torch.device("cpu"),
) -> SingleAssetData:
    """显式以 parquet 方式读取（等价于 load_data，仅供语义清晰时使用）。"""
    return load_data(path, max_backtrack_days, max_future_days, device)
