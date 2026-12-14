"""
边界条件专项测试（第三铁律的纵深补充）。

覆盖普通用例容易遗漏的临界点：
  - inf / NaN / 空数据 / 单行 / 大小写列名 / 零成交量 / 阈值精确边界
  - API 的 404 / 400 / 日期越界回退 / 空表达式
  - 命令构建的 mode 切换与缺省参数
这些边界正是"非法数据悄悄溜进挖掘"的高发区。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

from single_asset.validate import (
    MIN_ROWS, RECOMMENDED_ROWS, validate_frame, validate_single, validate_cross,
)
from single_asset.data import SingleAssetData, read_frame
from single_asset.panel_data import PanelData
from web.api import main as M
from web.api.catalog import CATALOG
from conftest import make_ohlcv, full_params


# ===========================================================================
# 数据校验边界
# ===========================================================================
def test_inf_value_is_blocked():
    """inf 是非法值，必须与 NaN 一样被拦截，不能静默剔除后放过。"""
    df = make_ohlcv()
    df.loc[5, "close"] = np.inf
    r = validate_single(df)
    assert r["usable"] is False, "inf 值必须被校验拦截"
    assert any("无穷" in e or "有限" in e or "解析" in e for e in r["errors"])


def test_nan_value_is_blocked():
    df = make_ohlcv()
    df.loc[5, "close"] = np.nan
    r = validate_single(df)
    assert r["usable"] is False
    assert any("无法解析" in e for e in r["errors"])


def test_all_inf_column_blocked():
    df = make_ohlcv()
    df["volume"] = np.inf
    r = validate_single(df)
    assert r["usable"] is False


def test_empty_dataframe_no_crash():
    r = validate_frame(pd.DataFrame())
    assert r["ok"] is False
    assert r["recommend"] == "none"
    assert r["single"]["usable"] is False
    assert r["cross"]["usable"] is False


def test_single_row_blocked():
    r = validate_single(make_ohlcv(n=1))
    assert r["usable"] is False
    assert any("不足以挖掘" in e for e in r["errors"])


def test_uppercase_columns_normalized():
    df = make_ohlcv()
    df.columns = [c.upper() for c in df.columns]
    r = validate_single(df)
    # 大小写不敏感：全大写列名仍应识别为规范数据
    assert r["usable"] is True


def test_zero_volume_is_valid():
    """成交量为 0 合法（停牌/无成交），不应被拦截。"""
    df = make_ohlcv()
    df["volume"] = 0.0
    r = validate_single(df)
    assert r["usable"] is True


def test_negative_volume_blocked():
    df = make_ohlcv()
    df.loc[5, "volume"] = -1.0
    r = validate_single(df)
    assert r["usable"] is False
    assert any("成交量必须非负" in e for e in r["errors"])


def test_exact_min_rows_boundary():
    """恰好 MIN_ROWS-1=90 行拒绝，恰好 MIN_ROWS=91 行通过。"""
    assert validate_single(make_ohlcv(n=MIN_ROWS - 1))["usable"] is False
    assert validate_single(make_ohlcv(n=MIN_ROWS))["usable"] is True


def test_exact_recommended_rows_boundary():
    """恰好 RECOMMENDED_ROWS-1 行有偏少警告，恰好 RECOMMENDED_ROWS 行无警告。"""
    low = validate_single(make_ohlcv(n=RECOMMENDED_ROWS - 1))
    exact = validate_single(make_ohlcv(n=RECOMMENDED_ROWS))
    assert any("偏少" in w for w in low["warnings"])
    assert not any("偏少" in w for w in exact["warnings"])


def test_cross_exact_date_boundary():
    """横截面恰好 90 交易日拒绝、91 交易日通过（每标的都有 91+ 行）。"""
    n90 = make_ohlcv(n=90, instruments=["A", "B"])
    n91 = make_ohlcv(n=91, instruments=["A", "B"])
    assert validate_cross(n90)["usable"] is False
    assert validate_cross(n91)["usable"] is True


def test_date_column_absent_uses_index():
    """无 date 列时单标的允许用索引当日期（不阻断）。"""
    df = make_ohlcv().drop(columns=["date"])
    r = validate_single(df)
    assert r["stats"]["date_col"] is False
    assert r["usable"] is True


# ===========================================================================
# 数据容器边界（构造期抛错而非挖掘期崩溃）
# ===========================================================================
def test_single_data_too_short_raises():
    from conftest import csv_bytes

    import tempfile, os

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tf:
        tf.write(csv_bytes(make_ohlcv(n=50)))
        path = tf.name
    try:
        with pytest.raises(ValueError, match="数据太短"):
            SingleAssetData(read_frame(path))
    finally:
        os.unlink(path)


def test_panel_data_too_few_stocks_raises():
    with pytest.raises(ValueError, match="至少"):
        PanelData(make_ohlcv(instruments=["ONLY"]))


def test_panel_data_too_short_raises():
    with pytest.raises(ValueError, match="面板太短"):
        PanelData(make_ohlcv(n=50, instruments=["A", "B"]))


# ===========================================================================
# API 边界
# ===========================================================================
def test_parse_empty_expression_400():
    with pytest.raises(HTTPException) as ei:
        M.parse_expression(M.ParseRequest(expression="   "))
    assert ei.value.status_code == 400


def test_train_status_unknown_404():
    with pytest.raises(HTTPException) as ei:
        M.train_status("__nonexistent__")
    assert ei.value.status_code == 404


def test_pool_detail_unknown_404():
    with pytest.raises(HTTPException) as ei:
        M.pool_detail("/nonexistent/pool.json")
    assert ei.value.status_code == 404


def test_resolve_data_path_unknown_404():
    with pytest.raises(HTTPException) as ei:
        M._resolve_data_path("__no_such_file__.csv")
    assert ei.value.status_code == 404


def test_resolve_split_out_of_range_falls_back():
    """用户填的切分日期越界时，自动回退到数据内 80/20，不产生负样本。"""
    from conftest import csv_bytes

    import tempfile, os

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tf:
        tf.write(csv_bytes(make_ohlcv(n=300)))
        path = tf.name
    try:
        train_end, oos_start = M._resolve_split(path, "2099-12-31", "2100-01-01")
        assert train_end != "2099-12-31"  # 已回退
        assert train_end < oos_start
    finally:
        os.unlink(path)


def test_build_command_unknown_method_400():
    with pytest.raises(HTTPException) as ei:
        M._build_command("__nope__", {})
    assert ei.value.status_code == 400


# ===========================================================================
# 命令构建边界
# ===========================================================================
def test_empty_params_use_defaults():
    """前端漏传参数时，命令构建应回退到 catalog 默认值，不崩。"""
    for m in CATALOG["methods"]:
        cmd = M._build_command(m["key"], {})
        assert cmd[1] == "-m"
        assert all("None" not in str(x) for x in cmd), m["key"]


def test_mode_flag_reflects_param():
    params = full_params()
    params.update(mode="cross", min_stocks=7)
    cmd = M._build_command("gp", params)
    assert "--mode" in cmd and "cross" in cmd
    assert "--min_stocks" in cmd and "7" in cmd
