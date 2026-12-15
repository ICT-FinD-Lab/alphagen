"""
同花顺金融数据服务（fuyao / hithink-finance）取数适配层。

把 fuyao 的 REST API 封装成平台内部的纯函数，供 Web 数据管理页调用：
  - 标的检索：GET /api/meta/tickers/search?q=...&limit=...
  - A股历史K线：GET /api/a-share/prices/historical?thscode=...&interval=1d&start=<ms>&end=<ms>&adjust=forward

设计约束（遵守项目铁律与安全要求）：
  1. 零新增依赖：用 Python 标准库 urllib，不引入 requests。
  2. API Key 只从环境变量读取（HITHINK_FINANCE_API_KEY，兼容 FUYAO_TOKEN/API_KEY），
     或由前端 sensitive 输入本次传入；绝不写日志、绝不落盘、绝不作为响应回显。
  3. 响应信封统一为 {code, message, request_id, data}，code!=0 即业务错误。
  4. HTTP 访问点收敛到 _http_get 单函数，单测用 monkeypatch 替换，永不真连外网。
  5. 毫秒时间戳按 Asia/Shanghai（UTC+8）解释为 yyyy-MM-dd，与平台日期列一致。
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional

BASE_URL = "https://fuyao.aicubes.cn"
PATH_SEARCH = "/api/meta/tickers/search"
PATH_HISTORICAL = "/api/a-share/prices/historical"
PATH_SNAPSHOT = "/api/a-share/prices/snapshot"

# 中国 A 股统一 UTC+8，无夏令时；用固定偏移避免 zoneinfo 时区库依赖。
CST = timezone(timedelta(hours=8))

# fuyao 官方约定的兼容环境变量（官方首选 HITHINK_FINANCE_API_KEY）
_KEY_ENV_VARS = ("HITHINK_FINANCE_API_KEY", "FUYAO_TOKEN", "API_KEY")

# 可注入的 HTTP GET 函数签名：(url, headers, timeout) -> dict
HttpGet = Callable[[str, Dict[str, str], int], Dict[str, Any]]


class FuyaoError(RuntimeError):
    """fuyao 取数的统一异常：对外只暴露 message 与上游 code，不含任何 key。"""

    def __init__(self, message: str, code: Optional[int] = None):
        super().__init__(message)
        self.code = code


def resolve_api_key(explicit: Optional[str] = None) -> Optional[str]:
    """解析 API Key：显式传入优先，其次环境变量。仅返回 key 本身，不做任何日志。"""
    for candidate in (explicit, *(os.environ.get(k) for k in _KEY_ENV_VARS)):
        if candidate and str(candidate).strip():
            return str(candidate).strip()
    return None


def key_configured(explicit: Optional[str] = None) -> bool:
    """仅返回是否配置了 key（供 /status 端点用），绝不返回 key 或掩码以外的信息。"""
    return resolve_api_key(explicit) is not None


def mask_key(key: Optional[str]) -> str:
    """给前端展示的掩码，首尾各留 3 位；空 key 返回空串。绝不返回完整 key。"""
    if not key:
        return ""
    s = str(key)
    if len(s) <= 6:
        return "***"
    return s[:3] + "***" + s[-3:]


def date_to_ms(date_str: str, *, end_of_day: bool = False) -> int:
    """yyyy-MM-dd -> 毫秒 Unix 时间戳（Asia/Shanghai 零点；end_of_day 取当日 23:59:59.999）。"""
    d = datetime.strptime(str(date_str).strip()[:10], "%Y-%m-%d")
    if end_of_day:
        d = d.replace(hour=23, minute=59, second=59, microsecond=999000)
    return int(d.replace(tzinfo=CST).timestamp() * 1000)


def ms_to_date(ms: Optional[int]) -> str:
    """毫秒 Unix 时间戳 -> yyyy-MM-dd（Asia/Shanghai）。None 返回空串。"""
    if ms is None:
        return ""
    return datetime.fromtimestamp(int(ms) / 1000, tz=CST).strftime("%Y-%m-%d")


def _http_get(url: str, headers: Dict[str, str], timeout: int) -> Dict[str, Any]:
    """唯一的真实 HTTP 出口。单测通过 monkeypatch 本函数避免联网。"""
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as ex:
        raise FuyaoError(f"HTTP {ex.code}: {ex.reason}") from ex
    except urllib.error.URLError as ex:
        raise FuyaoError(f"网络错误: {ex.reason}") from ex
    try:
        parsed = json.loads(raw)
    except Exception as ex:  # noqa: BLE001 - 上游可能返回 HTML 错误页
        raise FuyaoError(f"响应非 JSON: {raw[:120]}") from ex
    if not isinstance(parsed, dict):
        raise FuyaoError("响应信封格式错误（非对象）")
    return parsed


def _call(
    path: str,
    params: Dict[str, Any],
    api_key: Optional[str],
    http_get: HttpGet,
    timeout: int = 30,
) -> Dict[str, Any]:
    """带鉴权调用一个 REST 端点，解信封并返回 data；code!=0 抛 FuyaoError。"""
    if not api_key:
        raise FuyaoError("未配置 API Key：请在环境变量设置 HITHINK_FINANCE_API_KEY，或在页面填入本次 Key")
    query = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
    url = f"{BASE_URL}{path}?{query}"
    # key 只放在请求头，绝不拼进 URL/日志/异常消息
    env = http_get(url, {"X-api-key": api_key, "Accept": "application/json"}, timeout)
    code = env.get("code")
    if code not in (0, "0", None):
        raise FuyaoError(f"上游业务错误 code={code}: {env.get('message', '')}", code=code)
    data = env.get("data")
    return data if isinstance(data, dict) else {}


def search_tickers(
    q: str,
    api_key: Optional[str],
    limit: int = 10,
    http_get: Optional[HttpGet] = None,
    timeout: int = 30,
) -> List[Dict[str, Any]]:
    """标的检索：按名称 / ticker / thscode 跨市场消歧。返回规范化条目列表。"""
    if not q or not str(q).strip():
        return []
    getter = http_get or _http_get
    data = _call(
        PATH_SEARCH,
        {"q": str(q).strip(), "limit": max(1, min(50, int(limit)))},
        api_key, getter, timeout,
    )
    out: List[Dict[str, Any]] = []
    for it in data.get("item") or []:
        if not isinstance(it, dict):
            continue
        out.append({
            "thscode": it.get("thscode", ""),
            "ticker": it.get("ticker", ""),
            "name": it.get("name", ""),
            "exchange": it.get("exchange") or "",
            "asset_type": it.get("asset_type", ""),
            "currency": it.get("currency") or "CNY",
            "list_date": it.get("list_date") or "",
        })
    return out


def fetch_ohlcv(
    thscode: str,
    start: str,
    end: str,
    api_key: Optional[str],
    adjust: str = "forward",
    interval: str = "1d",
    http_get: Optional[HttpGet] = None,
    timeout: int = 30,
) -> List[Dict[str, Any]]:
    """拉单只标的历史 K 线，转成平台标准 OHLCV 行（含 amount/vwap）。

    fuyao 字段映射：
        date_ms    -> date (Asia/Shanghai, yyyy-MM-dd)
        open_price -> open
        high_price -> high
        low_price  -> low
        close_price-> close
        volume     -> volume
        turnover   -> amount（成交额，平台新增特征 $amount 的真实数据源）
        vwap       -> 用 turnover/volume 计算真实成交额加权均价（缺失时退化为典型价）
    """
    if not thscode or not str(thscode).strip():
        raise FuyaoError("thscode 不能为空")
    if interval not in ("1d", "1w", "1mo"):
        raise FuyaoError(f"不支持的 K 线周期 {interval!r}，可选 1d/1w/1mo")
    if adjust not in ("none", "forward", "backward"):
        raise FuyaoError(f"不支持的复权方式 {adjust!r}，可选 none/forward/backward")
    start_ms = date_to_ms(start)
    end_ms = date_to_ms(end, end_of_day=True)
    if end_ms < start_ms:
        raise FuyaoError("结束日期不能早于起始日期")

    getter = http_get or _http_get
    data = _call(
        PATH_HISTORICAL,
        {"thscode": str(thscode).strip(), "interval": interval,
         "start": start_ms, "end": end_ms, "adjust": adjust},
        api_key, getter, timeout,
    )
    rows: List[Dict[str, Any]] = []
    for it in data.get("item") or []:
        if not isinstance(it, dict):
            continue
        close = it.get("close_price")
        if close is None:  # 停牌/空值行丢弃，避免污染校验
            continue
        o = it.get("open_price")
        h = it.get("high_price")
        low = it.get("low_price")
        volume = it.get("volume")
        amount = it.get("turnover")
        # 真实 VWAP = 成交额 / 成交量；缺失/异常时退化为典型价 (H+L+C)/3
        vwap: Optional[float] = None
        try:
            if amount is not None and volume and float(volume) > 0:
                vwap = float(amount) / float(volume)
        except (TypeError, ValueError):
            vwap = None
        if vwap is None:
            triple = [x for x in (o, h, low) if x is not None]
            vwap = sum(float(x) for x in triple) / len(triple) if triple else float(close)
        rows.append({
            "date": ms_to_date(it.get("date_ms")),
            "open": o, "high": h, "low": low, "close": close,
            "volume": volume, "amount": amount, "vwap": round(float(vwap), 6),
        })
    if not rows:
        raise FuyaoError(f"标的 {thscode} 在 {start}~{end} 区间无 K 线数据")
    return rows
