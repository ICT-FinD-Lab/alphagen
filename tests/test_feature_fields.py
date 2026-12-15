"""新增特征字段守护测试（amount/return/turnover_rate/adj_close）。

三条铁律覆盖：
  1. 派生正确性：纯 OHLCV 数据能派生出 4 个新字段，且数值可验证；
  2. 真实列优先：CSV 提供了新字段列时保留真实值而非覆盖；
  3. 端到端可用：表达式引擎能把新字段当 Feature 求值；前后端 catalog 一致。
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
    assert len(FeatureType) == 10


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


def test_single_asset_exposes_10_channels():
    data = SingleAssetData(_frame(), max_backtrack_days=10, max_future_days=10)
    assert data.data.shape[1] == 10, "数据张量应暴露 10 个特征通道"


def test_panel_exposes_10_channels():
    df = _frame(80)
    panel = pd.concat([
        df.assign(instrument="A"), df.assign(instrument="B"),
    ], ignore_index=True)
    data = PanelData(panel, max_backtrack_days=10, max_future_days=10)
    assert data.data.shape[1] == 10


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
