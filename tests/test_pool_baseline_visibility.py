"""
白金迭代第 2 轮：让强基线（Alpha158+LGBM）的训练结果出现在结果列表中。

此前 pool_list 只 glob *_pool.json，而基线产物命名 alpha158_lgbm_*.json 且无 exprs，
导致"要超越的目标"在前端完全不可见。本测试守护两类产物的识别与正确映射。
"""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from web.api import main as main_mod
from web.api.main import app

client = TestClient(app)


@pytest.fixture
def out_dir(tmp_path, monkeypatch):
    """把 OUT_DIR 重定向到临时目录，构造两类真实产物。"""
    monkeypatch.setattr(main_mod, "OUT_DIR", tmp_path)
    # 因子池产物
    (tmp_path / "rl_pool.json").write_text(json.dumps({
        "exprs": ["Ref($close, 20)", "Mean($close, 10)"],
        "weights": [0.6, 0.4], "ics_ret": [0.12, 0.09],
        "best_ic_ret": 0.1345, "eval_cnt": 120,
    }))
    # 强基线产物（含 top_features，无 exprs）
    (tmp_path / "alpha158_lgbm_single.json").write_text(json.dumps({
        "oos_ic": 0.1200, "oos_rank_ic": 0.0922, "n_oos": 800,
        "top_features": [["RSQR5", 0.31], ["IMXD20", 0.22], ["CORR10", 0.15]],
    }))
    return tmp_path


def test_pool_list_includes_baseline(out_dir):
    items = client.get("/api/pool/list").json()["items"]
    by_name = {i["name"]: i for i in items}
    assert "rl_pool.json" in by_name
    assert "alpha158_lgbm_single.json" in by_name
    base = by_name["alpha158_lgbm_single.json"]
    assert base["kind"] == "baseline"
    assert base["best_ic"] == pytest.approx(0.12)
    assert base["size"] == 3  # 3 个 top_features
    pool = by_name["rl_pool.json"]
    assert pool["kind"] == "pool"
    assert pool["size"] == 2


def test_pool_detail_baseline_maps_features(out_dir):
    d = client.get("/api/pool/detail", params={"path": str(out_dir / "alpha158_lgbm_single.json")}).json()
    assert d["kind"] == "baseline"
    assert d["best_ic"] == pytest.approx(0.12)
    assert d["eval_cnt"] == 800
    assert len(d["rows"]) == 3
    assert d["rows"][0]["expr"] == "RSQR5"
    assert d["rows"][0]["weight"] == pytest.approx(0.31)


def test_pool_detail_pool_unchanged(out_dir):
    d = client.get("/api/pool/detail", params={"path": str(out_dir / "rl_pool.json")}).json()
    assert d["kind"] == "pool"
    assert d["best_ic"] == pytest.approx(0.1345)
    assert len(d["rows"]) == 2
    assert d["rows"][0]["expr"] == "Ref($close, 20)"


def test_pool_list_dedup(out_dir):
    """两处 glob 命中同一文件时不应重复（此处文件只匹配一次，守护去重逻辑）。"""
    items = client.get("/api/pool/list").json()["items"]
    paths = [i["path"] for i in items]
    assert len(paths) == len(set(paths))
