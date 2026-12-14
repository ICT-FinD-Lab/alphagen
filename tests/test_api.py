"""
后端 API 端点测试：数据校验链路 + 关键端点回归。

重点守护"非法数据在上传入口被 400 拒绝且不落盘"，以及校验报告结构化回传。
"""
from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

from web.api.main import DATA_DIR, app
from conftest import csv_bytes, make_ohlcv

client = TestClient(app)


@pytest.fixture(autouse=True)
def cleanup_uploads():
    """每个用例前后清理测试上传文件，避免污染 data_uploads/。"""
    prefixes = ("__t_", "__uploading____t_")
    yield
    if DATA_DIR.exists():
        for p in DATA_DIR.glob("*"):
            if p.name.startswith(prefixes):
                p.unlink(missing_ok=True)


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["ok"] is True


def test_catalog_endpoint():
    d = client.get("/api/catalog").json()
    # 平台精简为 4 种算法：RL / GP(官方gplearn) / LLM / Alpha158+LightGBM
    assert len(d["methods"]) == 4
    assert {m["key"] for m in d["methods"]} == {
        "single_asset_rl", "gp", "llm_only", "alpha158_lgbm"
    }
    assert "operators" in d and "global_config" in d


def test_validate_endpoint_auto():
    r = client.get("/api/data/validate", params={"name": "", "mode": "auto"})
    assert r.status_code == 200
    d = r.json()
    assert d["ok"] is True
    assert d["report"]["recommend"] == "single"
    assert "single" in d["report"] and "cross" in d["report"]


def test_validate_endpoint_single_mode():
    d = client.get("/api/data/validate", params={"name": "", "mode": "single"}).json()
    assert d["mode"] == "single"
    assert "result" in d


def test_validate_endpoint_cross_mode():
    d = client.get("/api/data/validate", params={"name": "", "mode": "cross"}).json()
    assert d["mode"] == "cross"
    assert d["result"]["usable"] is False  # 示例是单标的


def test_upload_good_data_accepted_with_report():
    payload = csv_bytes(make_ohlcv())
    r = client.post(
        "/api/data/upload",
        files={"file": ("__t_good.csv", payload, "text/csv")},
    )
    assert r.status_code == 200
    d = r.json()
    assert d["ok"] is True
    assert d["name"] == "__t_good.csv"
    assert "report" in d
    assert d["report"]["recommend"] == "single"


def test_upload_bad_data_rejected_400_with_report():
    bad = "date,open,close\n2020-01-01,10,10.1\n2020-01-02,10.1,10.2\n"
    r = client.post(
        "/api/data/upload",
        files={"file": ("__t_bad.csv", bad.encode(), "text/csv")},
    )
    assert r.status_code == 400
    d = r.json()
    assert isinstance(d["detail"], dict)
    assert "report" in d["detail"]
    assert d["detail"]["report"]["ok"] is False
    # 关键：非法数据绝不落盘
    assert not (DATA_DIR / "__t_bad.csv").exists()
    assert not (DATA_DIR / "__uploading____t_bad.csv").exists()


def test_upload_too_few_rows_rejected():
    r = client.post(
        "/api/data/upload",
        files={"file": ("__t_short.csv", csv_bytes(make_ohlcv(n=50)), "text/csv")},
    )
    assert r.status_code == 400
    assert not (DATA_DIR / "__t_short.csv").exists()


def test_generate_data_returns_report():
    r = client.post(
        "/api/data/generate",
        json={"filename": "__t_gen", "n_days": 300, "fmt": "csv", "seed": 1},
    )
    assert r.status_code == 200
    d = r.json()
    assert d["ok"] is True
    assert d["report"]["recommend"] == "single"
    (DATA_DIR / "__t_gen.csv").unlink(missing_ok=True)


def test_backtest_endpoint_regression():
    d = client.post(
        "/api/backtest/run",
        json={"expression": "", "data": "", "params": {}},
    ).json()
    assert d["ok"] is True
    assert "equity" in d and "metrics" in d


def test_expression_parse_and_evaluate():
    p = client.post("/api/expression/parse", json={"expression": "Sub(Div(Ref($close,20),$close),1)"}).json()
    assert p["ok"] is True
    ev = client.post(
        "/api/expression/evaluate",
        json={"expression": "Sub(Div(Ref($close,20),$close),1)"},
    ).json()
    assert ev["ok"] is True
    assert "ic" in ev and "ic_series" in ev


def test_train_dry_run_all_methods():
    """每个方法 dry_run 都能产出可执行命令（不真正起子进程）。"""
    from web.api.catalog import CATALOG
    from conftest import full_params as _full_params

    for m in CATALOG["methods"]:
        r = client.post(
            "/api/train/start",
            json={"method": m["key"], "params": _full_params(), "dry_run": True},
        )
        assert r.status_code == 200, m["key"]
        d = r.json()
        assert d["dry_run"] is True
        assert "-m" in d["command"]
