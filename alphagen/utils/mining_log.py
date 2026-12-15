"""结构化挖掘日志：统一格式 + 解析（子进程发射、后端解析共用，纯标准库）。

设计目标（解决"挖掘日志无时间戳/级别/耗时、前端纯文本"的痛点）：

  1. 发射：子进程用 MiningLogger.info/warn/ok/error 打点，输出形如
         [2026-12-15T09:16:16.123] [INFO ] [policy] 使用策略网络: lstm (+12ms)
     含 ISO 时间戳、级别(INFO/OK/WARN/ERROR)、阶段标签、距启动耗时。
  2. 解析：后端 _run_task 逐行调用 parse_log_line；匹配的结构化行转成
     {ts, level, stage, msg, elapsed_ms, structured=True}，未匹配的原始行
     （如 SB3 verbose、Traceback）转成 level=RAW 的兜底条目，保证不丢日志。
  3. 格式与解析互为逆：format_log_line 的输出能被 parse_log_line 精确还原。

不依赖 torch/pandas，可在主进程与子进程安全 import。
"""
from __future__ import annotations

import re
import time
from datetime import datetime
from typing import Dict, Optional

# [ts] [LEVEL ] [stage] msg (+123ms)；级别允许尾部空格补齐对齐
_LINE_RE = re.compile(
    r"^\[(?P<ts>[^\]]+)\]\s+\[(?P<level>[A-Z]+)\s*\]\s+\[(?P<stage>[^\]]+)\]\s+(?P<msg>.*)$"
)
_ELAPSED_RE = re.compile(r"\s+\(\+(?P<ms>\d+(?:\.\d+)?)ms\)\s*$")

VALID_LEVELS = ("INFO", "OK", "WARN", "ERROR")


def format_log_line(level: str, stage: str, msg: str, elapsed_ms: Optional[float] = None,
                    ts: Optional[str] = None) -> str:
    """生成一条结构化日志文本。level 未登记时按 INFO 处理。"""
    level = level.upper() if level.upper() in VALID_LEVELS else "INFO"
    ts = ts or datetime.now().isoformat(timespec="milliseconds")
    suffix = f" (+{elapsed_ms:.0f}ms)" if elapsed_ms is not None else ""
    return f"[{ts}] [{level:<5}] [{stage}] {msg}{suffix}"


def parse_log_line(line: str) -> Dict[str, object]:
    """把一行日志解析成结构化条目；非结构化行兜底为 RAW。"""
    raw = line.rstrip("\n")
    m = _LINE_RE.match(raw)
    if not m:
        return {"ts": None, "level": "RAW", "stage": "", "msg": raw,
                "elapsed_ms": None, "structured": False}
    msg = m.group("msg")
    elapsed_ms = None
    em = _ELAPSED_RE.search(msg)
    if em:
        elapsed_ms = float(em.group("ms"))
        msg = msg[: em.start()]
    level = m.group("level")
    if level not in VALID_LEVELS:
        level = "RAW"
    return {
        "ts": m.group("ts"),
        "level": level,
        "stage": m.group("stage"),
        "msg": msg,
        "elapsed_ms": elapsed_ms,
        "structured": True,
    }


class MiningLogger:
    """轻量结构化日志发射器，供训练子进程打里程碑。"""

    def __init__(self, stage: str = "main") -> None:
        self.stage = stage
        self._t0 = time.monotonic()

    def log(self, level: str, msg: str, stage: Optional[str] = None) -> str:
        elapsed = (time.monotonic() - self._t0) * 1000.0
        line = format_log_line(level, stage or self.stage, msg, elapsed_ms=elapsed)
        print(line, flush=True)
        return line

    def info(self, msg: str, stage: Optional[str] = None) -> str:
        return self.log("INFO", msg, stage)

    def ok(self, msg: str, stage: Optional[str] = None) -> str:
        return self.log("OK", msg, stage)

    def warn(self, msg: str, stage: Optional[str] = None) -> str:
        return self.log("WARN", msg, stage)

    def error(self, msg: str, stage: Optional[str] = None) -> str:
        return self.log("ERROR", msg, stage)
