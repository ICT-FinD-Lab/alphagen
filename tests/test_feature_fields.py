"""新增特征字段守护测试（amount/return/turnover_rate/adj_close/tr）。

三条铁律覆盖：
  1. 派生正确性：纯 OHLCV 数据能派生出 5 个新字段，且数值可验证；
  2. 真实列优先：CSV 提供了新字段列时保留真实值而非覆盖；
  3. 端到端可用：表达式引擎能把新字段当 Feature 求值；前后端 catalog 一致；
  4. TR 真实波幅：单标的数值正确、横截面按标的分组不串数据、ATR 表达式可组合。
"""
import numpy as np
import pandas as pd
import pytest
import torch

from alphagen.data.feature_type import FeatureType
from alphagen.data.expression import Feature
from single_asset.data import SingleAssetData, _normalize_columns, _derive_fields
from single_asset.panel_data import PanelData
from web.api.catalog import FEATURES as CATALOG_FEATURES


def _frame(n=120):
    idx = pd.bdate_range("2022-01-03", periods=n)
    close = np.linspace(10.0, 20.0, n)
    return pd.DataFrame({
        "date": idx.strftime("%Y-%m-%d"),
        "open": close * 0.99, "high": close * 1.02, "low": close * 0.97,
        "close": close, "volume": (np.arange(n) + 100).astype(float),
    })


def test_feature_type_new_values():
    assert int(FeatureType.AMOUNT) == 6
    assert int(FeatureType.RETURN) == 7
    assert int(FeatureType.TURNOVER_RATE) == 8
    assert int(FeatureType.ADJ_CLOSE) == 9
    assert int(FeatureType.TR) == 10
    assert len(FeatureType) == 11


def test_derive_fields_from_ohlcv_only():
    """纯 OHLCV 必须能派生出全部 4 个字段，不报错、无 NaN/inf。"""
    df = _derive_fields(_normalize_columns(_frame()))
    for c in ("amount", "return", "turnover_rate", "adj_close"):
        assert c in df.columns
        assert np.isfinite(df[c].to_numpy()).all(), f"{c} 存在 NaN/inf"


def test_amount_equals_close_times_volume():
    df = _derive_fields(_normalize_columns(_frame()))
    np.testing.assert_allclose(df["amount"].to_numpy(),
                               (df["close"] * df["volume"]).to_numpy())


def test_return_first_zero_and_pct_change():
    df = _derive_fields(_normalize_columns(_frame()))
    assert df["return"].iloc[0] == 0.0
    np.testing.assert_allclose(df["return"].iloc[1:].to_numpy(),
                               df["close"].pct_change().iloc[1:].to_numpy(), atol=1e-6)


def test_adj_close_falls_back_to_close():
    df = _derive_fields(_normalize_columns(_frame()))
    np.testing.assert_allclose(df["adj_close"].to_numpy(), df["close"].to_numpy())


def test_real_columns_take_precedence():
    """CSV 提供真实 amount/adj_close 列时不被派生覆盖。"""
    df = _frame()
    df["amount"] = 12345.0
    df["adj_close"] = df["close"] * 1.5
    out = _derive_fields(_normalize_columns(df))
    assert (out["amount"] == 12345.0).all()
    np.testing.assert_allclose(out["adj_close"].to_numpy(), (df["close"] * 1.5).to_numpy())


def test_aliases_normalized():
    """常见别名 amount/turnrate/adjclose 归一化到标准列名。"""
    df = _frame().rename(columns={"volume": "v"})
    df["turnrate"] = 2.0
    df["adjclose"] = df["close"]
    out = _normalize_columns(df)
    assert "amount" in out.columns and "turnover_rate" in out.columns and "adj_close" in out.columns
    assert (out["turnover_rate"] == 2.0).all()


def test_single_asset_exposes_11_channels():
    data = SingleAssetData(_frame(), max_backtrack_days=10, max_future_days=10)
    assert data.data.shape[1] == 11, "数据张量应暴露 11 个特征通道"


def test_panel_exposes_11_channels():
    df = _frame(80)
    panel = pd.concat([
        df.assign(instrument="A"), df.assign(instrument="B"),
    ], ignore_index=True)
    data = PanelData(panel, max_backtrack_days=10, max_future_days=10)
    assert data.data.shape[1] == 11


def test_expression_can_evaluate_new_features():
    """新增字段能作为 Feature 被表达式引擎求值。"""
    data = SingleAssetData(_frame(), max_backtrack_days=10, max_future_days=10)
    for ft in (FeatureType.AMOUNT, FeatureType.RETURN,
               FeatureType.TURNOVER_RATE, FeatureType.ADJ_CLOSE):
        vals = Feature(ft).evaluate(data, slice(0, 1))
        assert vals.shape[0] >= 1
        assert torch.isfinite(vals).all()
        assert str(Feature(ft)) == "$" + ft.name.lower()


def test_catalog_features_consistent_with_enum():
    cat_keys = {f["key"] for f in CATALOG_FEATURES}
    enum_keys = {f.name.lower() for f in FeatureType}
    assert cat_keys == enum_keys, f"catalog 与 FeatureType 不一致: {cat_keys ^ enum_keys}"


# ---------------------------------------------------------------------------
# TR（真实波幅）专项：ATR 由 $tr + 现有滚动算子组合，无需新增算子/焊死窗口
# ---------------------------------------------------------------------------
def _tr_frame():
    """构造 prev-close 与 H-L 不同的数据，确保三项 max 都被真正检验。"""
    return pd.DataFrame({
        "date": pd.bdate_range("2022-01-03", periods=5).strftime("%Y-%m-%d"),
        "open": [10, 11, 12, 13, 14.0],
        "high": [12, 13, 11, 15, 16.0],
        "low": [8, 9, 10, 11, 12.0],
        "close": [10.0, 9.0, 12.0, 14.0, 13.0],
        "volume": [100] * 5,
    })


def test_tr_true_range_numerically():
    """TR[t]=max(H-L,|H-Cprev|,|L-Cprev|)，首行退化为 H-L。"""
    out = _derive_fields(_normalize_columns(_tr_frame()))
    tr = out["tr"].to_numpy()
    # 首行：H-L=12-8=4（无前收，另两项视 0）
    assert abs(tr[0] - 4.0) < 1e-6
    # 次行：H=13,L=9,Cprev=10 -> max(4,3,1)=4
    assert abs(tr[1] - 4.0) < 1e-6
    # 第3行：H=11,L=10,Cprev=9 -> max(1,2,1)=2（由 |H-Cprev| 决定，非 H-L）
    assert abs(tr[2] - 2.0) < 1e-6
    # 第4行：H=15,L=11,Cprev=12 -> max(4,3,1)=4
    assert abs(tr[3] - 4.0) < 1e-6
    # 第5行：H=16,L=12,Cprev=14 -> max(4,2,2)=4
    assert abs(tr[4] - 4.0) < 1e-6


def test_tr_panel_grouped_by_instrument_no_leak():
    """横截面：两个价格量级差异巨大的标的，TR 不得跨标的串前收。"""
    rows = []
    # A 在 10 元量级，B 在 1000 元量级；若串数据，B 首行 |H-Cprev_A| 会高达 ~990
    for inst, base in [("A", 10.0), ("B", 1000.0)]:
        for d in range(4):
            c = base + d
            rows.append({"date": f"2022-01-0{d+1}", "instrument": inst,
                         "open": c, "high": c + 1, "low": c - 1,
                         "close": c, "volume": 100})
    df = pd.DataFrame(rows)
    out = _normalize_columns(df)  # 含 instrument 列，按标的分组派生
    a = out[out.instrument == "A"].sort_values("date")
    b = out[out.instrument == "B"].sort_values("date")
    # 每个标的每日 H-L=2，且自身前收使 |H-Cprev|<=2，故 TR 恒为 2
    assert np.allclose(a["tr"].to_numpy(), 2.0), a["tr"].tolist()
    assert np.allclose(b["tr"].to_numpy(), 2.0), b["tr"].tolist()


def test_tr_real_column_takes_precedence():
    df = _tr_frame()
    df["tr"] = 99.0
    out = _derive_fields(_normalize_columns(df))
    assert (out["tr"] == 99.0).all(), "CSV 提供真实 tr 列时不应被派生覆盖"


def test_atr_expression_composes_from_tr():
    """ATR 由 Mean/Ema($tr,N) 组合，表达式可解析可求值，窗口由 N 指定。"""
    from alphagen.config import OPERATORS
    from alphagen.data.parser import ExpressionParser

    parser = ExpressionParser(OPERATORS, ignore_case=True)
    data = SingleAssetData(_frame(n=160), max_backtrack_days=30, max_future_days=10)
    for expr in ("Mean($tr,14)", "Ema($tr,14)", "Div(Sub($close,Ref($close,20)),Mean($tr,20))"):
        node = parser.parse(expr)  # 不抛异常
        vals = node.evaluate(data, slice(0, 1))
        assert vals.shape[0] >= 1 and torch.isfinite(vals).all()


def test_catalog_has_atr_presets():
    from web.api.catalog import EXPRESSION_PRESETS
    names = {p["name"] for p in EXPRESSION_PRESETS}
    assert any("ATR" in n for n in names), "catalog 应提供 ATR 一键模板"
    exprs = {p["expr"] for p in EXPRESSION_PRESETS}
    assert "Mean($tr,14)" in exprs
