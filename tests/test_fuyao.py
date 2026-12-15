"""
同花顺 fuyao 数据接入测试（第三铁律：关键逻辑必须有单测守护）。

守护点：
  1. 响应信封解析：code!=0 业务错误、非 JSON、network 异常。
  2. HTTP 出口收敛：所有请求走可注入的 http_get，测试永不真连外网。
  3. 字段映射：date_ms->date(UTC+8)、turnover->amount、真实 vwap、空值行丢弃。
  4. API Key：唯一读取源为前端传入，绝不读环境变量；掩码不泄露完整 key；绝不进 URL。
  5. 端点行为：search 空查询/缺 key 400、fetch 缺 key 400/落盘+校验+路径穿越净化。
  6. 边界：日期先后、无效周期/复权、空数据、区间上限。
"""
from __future__ import annotations

import json
from pathlib import Path
from fastapi.testclient import TestClient

from web.api import fuyao as F
from web.api import main as main_mod
from web.api.main import app

client = TestClient(app)

# 一段真实形态的 fuyao 历史 K 线响应（信封包裹）
BARS = [
    {"date_ms": F.date_to_ms("2020-01-02"), "open_price": 10.0, "high_price": 11.0,
     "low_price": 9.5, "close_price": 10.5, "volume": 1000.0, "turnover": 10500.0},
    {"date_ms": F.date_to_ms("2020-01-03"), "open_price": 10.5, "high_price": 12.0,
     "low_price": 10.0, "close_price": 11.5, "volume": 2000.0, "turnover": 23000.0},
    # 停牌空值行，应被丢弃
    {"date_ms": F.date_to_ms("2020-01-06"), "open_price": None, "high_price": None,
     "low_price": None, "close_price": None, "volume": None, "turnover": None},
]


def env_ok(data):
    return {"code": 0, "message": "success", "request_id": "r1", "data": data}


def spy_get_factory(payload, calls):
    """返回一个记录 (url, headers, timeout) 的 fake http_get。"""
    def fake(url, headers, timeout):
        calls.append({"url": url, "headers": headers, "timeout": timeout})
        return payload
    return fake


# --------------------------------------------------------------------------
# 信封 / HTTP 出口
# --------------------------------------------------------------------------
def test_call_business_error_code_raises():
    calls = []
    getter = spy_get_factory({"code": 2001, "message": "invalid api key"}, calls)
    try:
        F.search_tickers("茅台", "k", http_get=getter)
        assert False, "应抛 FuyaoError"
    except F.FuyaoError as ex:
        assert ex.code == 2001 and "invalid api key" in str(ex)


def test_call_missing_key_raises_without_http():
    calls = []
    getter = spy_get_factory(env_ok({"item": []}), calls)
    try:
        F.search_tickers("茅台", None, http_get=getter)
        assert False
    except F.FuyaoError as ex:
        assert "API Key" in str(ex)
    assert calls == [], "无 key 时不应发起 HTTP"


def test_key_never_in_url_only_header():
    calls = []
    getter = spy_get_factory(env_ok({"item": []}), calls)
    F.search_tickers("600519", "ghp_SECRETKEY123", http_get=getter)
    url, headers = calls[0]["url"], calls[0]["headers"]
    assert "ghp_SECRETKEY123" not in url
    assert headers["X-api-key"] == "ghp_SECRETKEY123"


def test_search_tickers_maps_fields():
    payload = env_ok({"timestamp": 1, "item": [{
        "thscode": "601318.SH", "ticker": "601318", "name": "中国平安",
        "exchange": "SH", "asset_type": "a-share", "currency": "CNY", "list_date": "2007-03-01",
    }]})
    items = F.search_tickers("平安", "k", http_get=spy_get_factory(payload, []))
    assert items[0]["thscode"] == "601318.SH"
    assert items[0]["name"] == "中国平安"
    assert items[0]["asset_type"] == "a-share"
    assert all(k in items[0] for k in ("ticker", "exchange", "currency", "list_date"))


def test_search_empty_query_short_circuits():
    calls = []
    assert F.search_tickers("  ", "k", http_get=spy_get_factory(env_ok({}), calls)) == []
    assert calls == []


# --------------------------------------------------------------------------
# 字段映射 / 日期
# --------------------------------------------------------------------------
def test_fetch_ohlcv_field_mapping():
    rows = F.fetch_ohlcv("600519.SH", "2020-01-01", "2020-01-31", "k",
                         http_get=spy_get_factory(env_ok({"item": BARS}), []))
    assert len(rows) == 2  # 空值行丢弃
    r0 = rows[0]
    assert r0["date"] == "2020-01-02"
    assert r0["close"] == 10.5 and r0["volume"] == 1000.0
    assert r0["amount"] == 10500.0, "turnover 应映射为 amount"
    assert abs(r0["vwap"] - 10.5) < 1e-6, "vwap = turnover/volume = 10.5"


def test_fetch_vwap_fallback_to_typical_price():
    bars = [{
        "date_ms": F.date_to_ms("2020-01-02"), "open_price": 10.0, "high_price": 11.0,
        "low_price": 9.0, "close_price": 10.5, "volume": 0.0, "turnover": 0.0,
    }]
    rows = F.fetch_ohlcv("x", "2020-01-01", "2020-01-31", "k",
                         http_get=spy_get_factory(env_ok({"item": bars}), []))
    assert abs(rows[0]["vwap"] - 10.0) < 1e-6  # (10+11+9)/3


def test_fetch_empty_data_raises():
    try:
        F.fetch_ohlcv("x", "2020-01-01", "2020-01-31", "k",
                      http_get=spy_get_factory(env_ok({"item": []}), []))
        assert False
    except F.FuyaoError as ex:
        assert "无 K 线" in str(ex)


def test_date_conversion_shanghai():
    assert F.ms_to_date(F.date_to_ms("2020-01-01")) == "2020-01-01"
    assert F.date_to_ms("2020-01-01", end_of_day=True) > F.date_to_ms("2020-01-01")


# --------------------------------------------------------------------------
# 参数边界
# --------------------------------------------------------------------------
def test_invalid_interval_and_adjust_rejected():
    for kw in ({"interval": "1m"}, {"adjust": "bogus"}):
        try:
            F.fetch_ohlcv("x", "2020-01-01", "2020-01-31", "k",
                          http_get=spy_get_factory(env_ok({}), []), **kw)
            assert False
        except F.FuyaoError:
            pass


def test_end_before_start_rejected():
    try:
        F.fetch_ohlcv("x", "2020-03-01", "2020-01-01", "k",
                      http_get=spy_get_factory(env_ok({}), []))
        assert False
    except F.FuyaoError as ex:
        assert "不能早于" in str(ex)


# --------------------------------------------------------------------------
# API Key 解析 / 掩码（唯一读取源 = 前端传入，永远不读环境变量）
# --------------------------------------------------------------------------
def test_normalize_key_only_from_explicit(monkeypatch):
    """即便环境变量存在，也不得被当作 key 来源（常量/变量前端维护铁律）。"""
    for name in ("HITHINK_FINANCE_API_KEY", "FUYAO_TOKEN", "API_KEY"):
        monkeypatch.setenv(name, f"env-{name}")
    assert F.normalize_api_key("  front-key  ") == "front-key"
    assert F.normalize_api_key("") is None
    assert F.normalize_api_key("   ") is None
    assert F.normalize_api_key(None) is None


def test_no_env_var_reference_in_source():
    """源码级守护：fuyao 适配层不得再出现任何环境变量名或 os.environ。"""
    src = Path(F.__file__).read_text(encoding="utf-8")
    for token in ("os.environ", "HITHINK_FINANCE_API_KEY", "FUYAO_TOKEN", "_KEY_ENV_VARS"):
        assert token not in src, f"fuyao.py 不应再引用 {token}"


def test_mask_key_never_full():
    fake = "ghp_TESTFAKEKEY0000000000000000000END"
    masked = F.mask_key(fake)
    assert "..." not in masked and fake not in masked
    assert masked.startswith("ghp") and masked.endswith("END")
    assert F.mask_key("") == ""
    assert F.mask_key("abc") == "***"


# --------------------------------------------------------------------------
# API 端点（TestClient，mock http_get）
# --------------------------------------------------------------------------
def test_fetch_requires_api_key(monkeypatch, tmp_path):
    """fetch 缺 key：422（Pydantic 必填），后端不回退任何默认值或环境变量。"""
    monkeypatch.setattr(main_mod, "DATA_DIR", tmp_path)
    monkeypatch.setenv("HITHINK_FINANCE_API_KEY", "env-should-not-be-used")
    r = client.post("/api/data/fuyao/fetch", json={
        "thscode": "x", "start": "2020-01-01", "end": "2020-01-31",
    })
    assert r.status_code == 422


def test_fetch_endpoint_saves_and_validates(tmp_path, monkeypatch):
    monkeypatch.setattr(main_mod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(F, "_http_get", spy_get_factory(env_ok({"item": BARS}), []))
    r = client.post("/api/data/fuyao/fetch", json={
        "thscode": "600519.SH", "start": "2020-01-01", "end": "2020-01-31",
        "filename": "kline.csv", "api_key": "k",
    })
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["ok"] and d["rows"] == 2
    assert "amount" in d["columns"] and "vwap" in d["columns"]
    assert d["thscode"] == "600519.SH"
    assert (tmp_path / "kline.csv").exists()
    assert d["report"]["ok"] in (True, False)  # 校验报告结构存在


def test_fetch_endpoint_path_traversal_sanitized(tmp_path, monkeypatch):
    monkeypatch.setattr(main_mod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(F, "_http_get", spy_get_factory(env_ok({"item": BARS}), []))
    r = client.post("/api/data/fuyao/fetch", json={
        "thscode": "600519.SH", "start": "2020-01-01", "end": "2020-01-31",
        "filename": "../../evil.csv", "api_key": "k",
    })
    assert r.status_code == 200
    assert r.json()["name"] == "evil.csv"
    assert (tmp_path / "evil.csv").exists()
    assert not (tmp_path.parent / "evil.csv").exists()


def test_fetch_endpoint_parquet(tmp_path, monkeypatch):
    monkeypatch.setattr(main_mod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(F, "_http_get", spy_get_factory(env_ok({"item": BARS}), []))
    r = client.post("/api/data/fuyao/fetch", json={
        "thscode": "x", "start": "2020-01-01", "end": "2020-01-31",
        "filename": "kline.data", "fmt": "parquet", "api_key": "k",
    })
    assert r.status_code == 200 and r.json()["name"] == "kline.parquet"
    assert (tmp_path / "kline.parquet").exists()


def test_fetch_endpoint_upstream_error_400(monkeypatch, tmp_path):
    monkeypatch.setattr(main_mod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(F, "_http_get", spy_get_factory(
        {"code": 2001, "message": "invalid api key"}, []))
    r = client.post("/api/data/fuyao/fetch", json={
        "thscode": "x", "start": "2020-01-01", "end": "2020-01-31", "api_key": "bad",
    })
    assert r.status_code == 400
    assert "2001" in r.json()["detail"]


def test_search_endpoint_empty_query():
    r = client.post("/api/data/fuyao/search", json={"q": "  ", "api_key": "k"})
    assert r.status_code == 200 and r.json()["items"] == []


def test_search_requires_api_key():
    """search 缺 key：422；有 env 也不得被回退使用。"""
    import os
    os.environ["HITHINK_FINANCE_API_KEY"] = "env-should-not-be-used"
    try:
        r = client.post("/api/data/fuyao/search", json={"q": "茅台"})
        assert r.status_code == 422
    finally:
        os.environ.pop("HITHINK_FINANCE_API_KEY", None)


def test_search_endpoint_post_body_key(monkeypatch):
    """检索参数走 POST body，key 经 header 传给上游、不进 URL。"""
    calls = []
    monkeypatch.setattr(F, "_http_get", spy_get_factory(env_ok({"item": []}), calls))
    r = client.post("/api/data/fuyao/search", json={"q": "茅台", "api_key": "front-key", "limit": 5})
    assert r.status_code == 200, r.text
    assert "front-key" not in calls[0]["url"]
    assert calls[0]["headers"]["X-api-key"] == "front-key"
    assert "limit=5" in calls[0]["url"]
