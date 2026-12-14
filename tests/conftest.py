"""
pytest 公共夹具：确定性构造规范 / 各类不规范 OHLCV 数据。
所有测试数据在内存中生成，不写磁盘、不污染 data_uploads/。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def make_ohlcv(
    n: int = 300,
    *,
    flat: bool = False,
    instruments: list[str] | None = None,
    fracs: list[float] | None = None,
    text_bad: bool = False,
    negative: bool = False,
    dup_date: bool = False,
    cols: list[str] | None = None,
    ohlc_inconsistent: bool = False,
) -> pd.DataFrame:
    """构造一份几何上行的 OHLCV 数据；按需注入一种不规范因素。"""
    dates = pd.bdate_range("2020-01-01", periods=n)
    close = np.full(n, 10.0) if flat else np.linspace(10.0, 20.0, n)
    df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "open": close * 0.99,
            "high": close * 1.02,
            "low": close * 0.97,
            "close": close,
            "volume": (np.arange(n) + 100).astype(float),
        }
    )
    if ohlc_inconsistent:
        # 制造 high < close 的逻辑矛盾
        df.loc[10, "high"] = df.loc[10, "close"] - 5.0
    if text_bad:
        df["close"] = df["close"].astype(object)
        df.loc[5, "close"] = "N/A"
    if negative:
        df["close"] = df["close"].astype(object)
        df.loc[6, "close"] = -1.0
    if dup_date:
        df.loc[7, "date"] = df.loc[6, "date"]
    if instruments:
        rows = []
        for s, f in zip(instruments, fracs or [1.0] * len(instruments)):
            d = df.iloc[: int(n * f)].copy()
            d["instrument"] = s
            rows.append(d)
        df = pd.concat(rows, ignore_index=True)
    if cols is not None:
        df = df[cols]
    return df


@pytest.fixture
def good_single() -> pd.DataFrame:
    return make_ohlcv()


@pytest.fixture
def good_panel() -> pd.DataFrame:
    return make_ohlcv(instruments=["A", "B", "C"])


def csv_bytes(df: pd.DataFrame) -> bytes:
    import io

    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    return buf.getvalue()


def full_params() -> dict:
    """覆盖 catalog 全部方法参数的一份取值（取默认值，data 留空走示例）。"""
    from web.api.catalog import CATALOG

    seen = {}
    for m in CATALOG["methods"]:
        for p in m["params"]:
            seen.setdefault(p["key"], p.get("default", ""))
    seen.setdefault("data", "")
    return seen
