"""
数据导入校验单元测试（第三铁律：非法数据必须在入口被提前发现）。

覆盖 validate.py 的全部边界：
  - 规范单标的 / 规范面板双口径可用
  - 缺列 / 非数值 / 负价格 / 行数不足 / 恒定价 / 标的不足 → 阻断
  - 样本偏少 / OHLC 逻辑异常 / 重复日期 / 面板稀疏 → 警告
  - 列名别名归一化与单一真相源
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from single_asset.validate import (
    DEFAULT_BACKTRACK,
    DEFAULT_FUTURE,
    MIN_ROWS,
    RECOMMENDED_ROWS,
    normalize_columns,
    validate_cross,
    validate_frame,
    validate_single,
)
from single_asset.data import COLUMN_ALIASES, REQUIRED_OHLCV

from conftest import make_ohlcv


# ---------------------------------------------------------------------------
# 规范数据：双口径判定
# ---------------------------------------------------------------------------
def test_good_single_is_usable(good_single):
    r = validate_single(good_single)
    assert r["usable"] is True
    assert r["errors"] == []
    assert r["stats"]["rows_valid"] == len(good_single)


def test_good_panel_both_modes_usable(good_panel):
    r = validate_frame(good_panel)
    assert r["ok"] is True
    assert set(r["usable_modes"]) == {"single", "cross"}
    # 两者都可用时推荐 cross
    assert r["recommend"] == "cross"


def test_good_single_recommends_single(good_single):
    r = validate_frame(good_single)
    assert r["recommend"] == "single"
    assert r["cross"]["usable"] is False  # 无 instrument 列


# ---------------------------------------------------------------------------
# 阻断级：导入后必定无法挖掘
# ---------------------------------------------------------------------------
def test_missing_required_column_blocked(good_single):
    df = good_single[["date", "open", "close"]]
    r = validate_single(df)
    assert r["usable"] is False
    assert any("缺少必要列" in e for e in r["errors"])


def test_non_numeric_text_blocked():
    r = validate_single(make_ohlcv(text_bad=True))
    assert r["usable"] is False
    assert any("无法解析为数字" in e for e in r["errors"])
    assert "close" in r["stats"]["non_numeric_cells"]


def test_negative_price_blocked():
    r = validate_single(make_ohlcv(negative=True))
    assert r["usable"] is False
    assert any("价格必须为正" in e for e in r["errors"])


def test_too_few_rows_blocked():
    n = DEFAULT_BACKTRACK + DEFAULT_FUTURE  # 恰好不够 MIN_ROWS
    r = validate_single(make_ohlcv(n=n))
    assert r["usable"] is False
    assert any("不足以挖掘" in e for e in r["errors"])
    assert MIN_ROWS == DEFAULT_BACKTRACK + DEFAULT_FUTURE + 1


def test_constant_close_blocked():
    r = validate_single(make_ohlcv(flat=True))
    assert r["usable"] is False
    assert any("恒定" in e for e in r["errors"])


def test_cross_needs_multiple_instruments():
    r = validate_cross(make_ohlcv(instruments=["ONLY_ONE"]))
    assert r["usable"] is False
    assert any("至少需要 2 个标的" in e for e in r["errors"])


def test_cross_needs_date_and_instrument(good_single):
    r = validate_cross(good_single)  # 单标的数据无 instrument
    assert r["usable"] is False
    assert "instrument" in " ".join(r["errors"])


def test_bad_date_blocked():
    df = make_ohlcv()
    df["date"] = df["date"].astype(object)
    df.loc[3, "date"] = "not-a-date"
    r = validate_single(df)
    assert r["usable"] is False
    assert any("日期列" in e and "无法解析" in e for e in r["errors"])


def test_all_modes_unusable_summary():
    bad = make_ohlcv(n=50)  # 行数不足，single/cross 都不行
    r = validate_frame(bad)
    assert r["ok"] is False
    assert r["usable_modes"] == []
    assert r["recommend"] == "none"
    assert r["summary"].startswith("两种口径均不可用")


# ---------------------------------------------------------------------------
# 警告级：能挖但提示质量风险
# ---------------------------------------------------------------------------
def test_small_sample_warning(good_single):
    df = make_ohlcv(n=RECOMMENDED_ROWS - 20)  # >91 但 <250
    r = validate_single(df)
    assert r["usable"] is True
    assert any("偏少" in w for w in r["warnings"])


def test_ohlc_inconsistency_warning():
    r = validate_single(make_ohlcv(ohlc_inconsistent=True))
    assert r["usable"] is True
    assert r["stats"]["ohlc_inconsistent_rows"] >= 1
    assert any("OHLC" in w for w in r["warnings"])


def test_duplicate_date_warning():
    r = validate_single(make_ohlcv(dup_date=True))
    assert r["usable"] is True
    assert r["stats"]["duplicate_dates"] >= 1
    assert any("重复" in w for w in r["warnings"])


def test_sparse_panel_coverage_warning():
    r = validate_cross(make_ohlcv(instruments=["A", "B", "C"], fracs=[1.0, 0.2, 0.15]))
    assert r["stats"]["panel_coverage"] < 0.5
    assert any("覆盖率" in w for w in r["warnings"])


def test_multi_symbol_single_mode_warns_about_mixing(good_panel):
    """long 面板当单标的用会混标的，single 口径应给出明确警告。"""
    r = validate_single(good_panel)
    assert r["usable"] is True
    assert any("混成一条序列" in w or "cross" in w for w in r["warnings"])


# ---------------------------------------------------------------------------
# 列名归一化与单一真相源
# ---------------------------------------------------------------------------
def test_column_alias_normalization():
    df = pd.DataFrame(
        {
            "Date": ["2020-01-01"], "O": [1], "H": [2],
            "L": [0.5], "C": [1.5], "VOL": [100],
        }
    )
    norm = normalize_columns(df)
    assert REQUIRED_OHLCV.issubset(set(norm.columns))
    assert "date" in norm.columns
    assert "instrument" not in norm.columns


def test_instrument_alias_normalization():
    df = make_ohlcv().rename(columns={"date": "Date"})
    df["Symbol"] = "A"
    norm = normalize_columns(df)
    assert "instrument" in norm.columns
    assert "symbol" not in norm.columns


def test_required_ohlcv_is_source_of_truth():
    assert REQUIRED_OHLCV == {"open", "high", "low", "close", "volume"}
    assert "close" in COLUMN_ALIASES and "price" in COLUMN_ALIASES
    assert "instrument" in COLUMN_ALIASES and "ticker" in COLUMN_ALIASES


# ---------------------------------------------------------------------------
# pandera 官方 schema 作为校验引擎的契约
# ---------------------------------------------------------------------------
def test_pandera_schema_classifies_infinite_values():
    """inf 由 pandera finite check 拦截并归类到 non_finite_cells。"""
    df = make_ohlcv()
    df.loc[5, "close"] = np.inf
    r = validate_single(df)
    assert r["usable"] is False
    assert r["stats"]["non_finite_cells"].get("close") == 1
    assert r["stats"]["non_numeric_cells"] == {}


def test_pandera_schema_classifies_text_and_negative():
    """文本与非正值分别由 coerce/范围 check 归类，互不混淆。"""
    text = make_ohlcv()
    text["close"] = text["close"].astype(object)
    text.loc[5, "close"] = "oops"
    rt = validate_single(text)
    assert rt["stats"]["non_numeric_cells"].get("close") == 1

    neg = make_ohlcv()
    neg.loc[5, "close"] = -1.0
    rn = validate_single(neg)
    assert rn["stats"]["invalid_value_cells"].get("close") == 1
