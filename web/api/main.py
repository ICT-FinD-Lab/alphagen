"""
AlphaGen Studio — FastAPI 后端
把后端所有能力暴露为 REST API，供前后端分离的前端看板调用。

启动:
    cd /workspace/alphagen
    uvicorn web.api.main:app --host 0.0.0.0 --port 8000
"""
import os
import sys
import json
import uuid
import subprocess
import threading
import traceback
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List

from fastapi import FastAPI, UploadFile, File, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

# 让后端能 import alphagen 包
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from web.api.catalog import CATALOG  # noqa: E402
from web.api import config_store  # noqa: E402
from web.api import fuyao as fuyao_client  # noqa: E402
from web.api.runlog import StageTracer, make_trace  # noqa: E402
from alphagen.utils.mining_log import parse_log_line  # noqa: E402

# 启动时把已保存的全局配置注入环境变量，使主进程内 import 的 alphagen.config 也读到最新值
config_store.apply_to_env()

app = FastAPI(title="AlphaGen Studio API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR = REPO_ROOT / "data_uploads"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 单文件上传上限 50MB，防 OOM
DATA_DIR.mkdir(exist_ok=True)
OUT_DIR = REPO_ROOT / "out"
DEMO_DIR = Path(__file__).resolve().parent / "demo"
DEMO_DIR.mkdir(exist_ok=True)
TASKS_DIR = DEMO_DIR / "tasks"
TASKS_DIR.mkdir(exist_ok=True)


# ===========================================================================
# 请求体模型
# ===========================================================================
class ParseRequest(BaseModel):
    expression: str


class EvaluateRequest(BaseModel):
    expression: str
    data: str = ""            # 数据文件名(相对 DATA_DIR)或绝对路径；空则用示例数据
    target_horizon: int = 5
    train_end: str = ""       # 评价截止日；留空=用数据全区间
    ic_period: int = 20       # 滚动 IC / ICIR 周期
    max_backtrack_days: int = 60


class GenerateDataRequest(BaseModel):
    filename: str = "demo_ohlcv.csv"
    n_days: int = Field(default=1200, ge=30, le=100000)
    fmt: str = "csv"          # csv / parquet

    @field_validator("filename")
    @classmethod
    def _safe_filename(cls, v: str) -> str:
        # 拒绝路径遍历：只保留纯文件名，防止写到 DATA_DIR 之外
        name = Path(v or "").name
        if not name or name in (".", ".."):
            return "generated.csv"
        return name

    seed: int = 42
    start: str = "2018-01-01"
    drift: float = 0.0003     # GBM 日漂移
    volatility: float = 0.015  # GBM 日波动
    start_price: float = 10.0
    open_noise: float = 0.004
    hl_noise: float = 0.006
    volume_mu: float = 14.0
    volume_sigma: float = 0.5


class FuyaoSearchRequest(BaseModel):
    """同花顺 fuyao 标的检索请求。q 与 api_key 均由前端本次传入，key 不进 URL。"""
    q: str = Field(default="", min_length=0)
    limit: int = Field(default=10, ge=1, le=50)
    api_key: str = Field(..., min_length=1)  # 敏感：前端必传


class FuyaoFetchRequest(BaseModel):
    """同花顺 fuyao 历史 K 线拉取请求。所有参数由前端传入，api_key 必填且仅本次使用。"""
    thscode: str = Field(default="600519.SH", min_length=1)
    start: str = Field(default="2018-01-01", min_length=1)
    end: str = ""
    adjust: str = "forward"   # none / forward / backward
    interval: str = "1d"      # 1d / 1w / 1mo
    filename: str = "fuyao_data.csv"
    fmt: str = "csv"          # csv / parquet
    api_key: str = Field(..., min_length=1)  # 敏感：前端必传，绝不读环境变量/落盘/回显

    @field_validator("filename")
    @classmethod
    def _safe_filename(cls, v: str) -> str:
        name = Path(v or "").name
        if not name or name in (".", ".."):
            return "fuyao_data.csv"
        return name

    @field_validator("end")
    @classmethod
    def _default_end(cls, v: str) -> str:
        return (v or "").strip() or datetime.now().strftime("%Y-%m-%d")


class TrainRequest(BaseModel):
    method: str
    params: Dict[str, Any]
    dry_run: bool = False     # True 只返回命令，不真正执行


class BacktestRequest(BaseModel):
    params: Dict[str, Any]
    expression: str = ""
    data: str = ""


# ===========================================================================
# 工具函数
# ===========================================================================
def _resolve_data_path(name: str) -> Path:
    if not name:
        # 优先示例数据
        demo = DEMO_DIR / "demo_ohlcv.csv"
        if demo.exists():
            return demo
        demo = _ensure_demo_data()
        return demo
    p = Path(name)
    if p.is_absolute() and p.exists():
        return p
    candidate = DATA_DIR / name
    if candidate.exists():
        return candidate
    candidate2 = DEMO_DIR / name
    if candidate2.exists():
        return candidate2
    raise HTTPException(404, f"数据文件不存在: {name}")


def _ensure_demo_data() -> Path:
    """生成一份确定性的示例 OHLCV 数据（几何布朗运动 + 成交量为示例数据）。"""
    import numpy as np
    import pandas as pd
    target = DEMO_DIR / "demo_ohlcv.csv"
    if target.exists():
        return target
    np.random.seed(42)
    n = 1200
    dates = pd.bdate_range("2018-01-01", periods=n)
    ret = np.random.normal(0.0003, 0.015, n)
    close = 10.0 * np.exp(np.cumsum(ret))
    open_ = close * (1 + np.random.normal(0, 0.004, n))
    high = np.maximum(open_, close) * (1 + np.abs(np.random.normal(0, 0.006, n)))
    low = np.minimum(open_, close) * (1 - np.abs(np.random.normal(0, 0.006, n)))
    volume = np.random.lognormal(14, 0.5, n)
    vwap = (high + low + close) / 3
    df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "open": open_, "high": high, "low": low,
        "close": close, "volume": volume, "vwap": vwap,
    })
    df.to_csv(target, index=False)
    return target


def _get_features():
    from alphagen.data.feature_type import FeatureType
    return FeatureType


def _make_parser():
    from alphagen.data.parser import ExpressionParser
    from alphagen.data.expression import Greater, Less, Sub
    return ExpressionParser(
        _all_operators(),
        ignore_case=True,
        non_positive_time_deltas_allowed=True,
        additional_operator_mapping={"Max": [Greater], "Min": [Less], "Delta": [Sub]},
    )


def _all_operators():
    from alphagen.data import expression as E
    return E.Operators


def _fmt_num(x, nd=4):
    try:
        if x is None:
            return None
        return round(float(x), nd)
    except Exception:
        return None


# ===========================================================================
# 1. 元数据 / 系统
# ===========================================================================
@app.get("/api/health")
def health():
    return {"ok": True, "time": datetime.now().isoformat()}


@app.get("/api/catalog")
def get_catalog():
    # 全局配置可能被前端在运行时修改，动态刷新以免返回模块加载时的旧快照
    catalog = dict(CATALOG)
    catalog["global_config"] = config_store.schema_for_catalog()
    return catalog


@app.get("/api/system/status")
def system_status():
    import importlib
    mods = ["fastapi", "torch", "numpy", "pandas", "pyarrow", "gymnasium",
            "stable_baselines3", "sb3_contrib", "qlib", "gplearn"]
    deps = {}
    for m in mods:
        try:
            mod = importlib.import_module(m)
            deps[m] = {"installed": True, "version": getattr(mod, "__version__", "?")}
        except Exception:
            deps[m] = {"installed": False, "version": None}
    try:
        import torch
        gpu = torch.cuda.is_available()
        device = torch.cuda.get_device_name(0) if gpu else "CPU"
    except Exception:
        gpu, device = False, "unknown"
    # 统计结果产物
    n_pools = len(list(OUT_DIR.rglob("*_pool.json"))) if OUT_DIR.exists() else 0
    n_tasks = len(list(TASKS_DIR.glob("*.json"))) if TASKS_DIR.exists() else 0
    return {
        "deps": deps,
        "gpu_available": gpu,
        "device": device,
        "python": sys.version.split()[0],
        "repo_root": str(REPO_ROOT),
        "stats": {"saved_pools": n_pools, "tasks": n_tasks},
    }


# ===========================================================================
# 1b. 运行时全局配置（前端 Settings 可编辑并真实生效）
# ===========================================================================
@app.get("/api/config")
def config_get():
    return {"ok": True, "config": config_store.load_config(), "schema": config_store.SCHEMA}


@app.post("/api/config")
def config_set(payload: Dict[str, Any] = Body(...)):
    cfg = config_store.save_config(payload)
    config_store.apply_to_env()  # 立即对主进程后续 import 生效
    return {"ok": True, "config": cfg, "env": config_store.config_to_env(cfg)}


@app.post("/api/config/reset")
def config_reset():
    cfg = config_store.reset_config()
    config_store.apply_to_env()
    return {"ok": True, "config": cfg, "env": config_store.config_to_env(cfg)}


# ===========================================================================
# 2. 表达式：解析 / 求值
# ===========================================================================
@app.post("/api/expression/parse")
def parse_expression(req: ParseRequest):
    expr = req.expression.strip()
    if not expr:
        raise HTTPException(400, "表达式为空")
    try:
        parser = _make_parser()
        e = parser.parse(expr)
        return {"ok": True, "expression": str(e), "error": None}
    except Exception as ex:
        return {"ok": False, "expression": expr, "error": f"{type(ex).__name__}: {ex}"}


@app.post("/api/expression/evaluate")
def evaluate_expression(req: EvaluateRequest):
    """解析表达式 → 计算时序 IC / RankIC / ICIR / IC 序列。"""
    try:
        import torch
        from single_asset.data import load_data
        from single_asset.calculator import TimeSeriesAlphaCalculator
        from alphagen.data.expression import Feature, Ref
        from alphagen.data.feature_type import FeatureType

        path = _resolve_data_path(req.data)
        data_all = load_data(str(path), max_backtrack_days=req.max_backtrack_days,
                             max_future_days=max(30, req.target_horizon + 5),
                             device=torch.device("cpu"))
        dates = data_all.dates
        end_idx = int(dates.searchsorted(req.train_end)) if req.train_end else data_all.n_days
        end_idx = max(end_idx, 60)
        data = data_all[:end_idx]
        if data.n_days < 30:
            raise ValueError(f"训练区间数据过短({data.n_days}天)，请把训练截止日调后")

        close = Feature(FeatureType.CLOSE)
        target = Ref(close, -req.target_horizon) / close - 1.0
        calc = TimeSeriesAlphaCalculator(data, target=target)

        parser = _make_parser()
        e = parser.parse(req.expression.strip())
        ic = calc.calc_single_IC_ret(e)
        ric = calc.calc_single_rIC_ret(e)
        icir = calc.calc_icir(e, period=req.ic_period)
        ic_series = calc.calc_ic_series(e, period=req.ic_period)
        vals = calc.evaluate_alpha(e)

        #  downsamples IC 序列用于前端画图
        s = ic_series.detach().cpu().numpy()
        step = max(1, len(s) // 120)
        s = s[::step]
        return {
            "ok": True,
            "expression": str(e),
            "n_days": data.n_days,
            "ic": _fmt_num(ic),
            "rank_ic": _fmt_num(ric),
            "icir": _fmt_num(icir),
            "ic_series": [_fmt_num(float(x), 5) for x in s],
            "factor_min": _fmt_num(float(vals.min()), 5),
            "factor_max": _fmt_num(float(vals.max()), 5),
            "factor_mean": _fmt_num(float(vals.mean()), 5),
        }
    except Exception as ex:
        return {"ok": False, "error": f"{type(ex).__name__}: {ex}", "trace": traceback.format_exc()[-800:]}


# ===========================================================================
# 3. 数据管理
# ===========================================================================
@app.get("/api/data/list")
def data_list():
    items = []
    for d, label in [(DATA_DIR, "uploaded"), (DEMO_DIR, "demo")]:
        for p in sorted(d.glob("*")):
            if p.suffix.lower() in {".csv", ".parquet", ".pq", ".feather", ".ft", ".gz", ".txt"}:
                items.append({
                    "name": p.name,
                    "source": label,
                    "size_kb": round(p.stat().st_size / 1024, 1),
                    "path": str(p),
                    "modified": datetime.fromtimestamp(p.stat().st_mtime).isoformat(),
                })
    return {"items": items}


def _validate_uploaded(df) -> Dict[str, Any]:
    """对上传数据做导入校验，返回结构化报告（两种口径双评）。"""
    from single_asset.validate import validate_frame
    return validate_frame(df)


@app.post("/api/data/upload")
async def data_upload(file: UploadFile = File(...)):
    safe = Path(file.filename or "upload.csv").name
    dest = DATA_DIR / safe
    # 流式分块读取并限制总大小，防止恶意大文件一次性读入内存导致 OOM
    tmp = DATA_DIR / ("__uploading__" + safe)
    total = 0
    try:
        with open(tmp, "wb") as f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    f.close()
                    tmp.unlink(missing_ok=True)
                    raise HTTPException(
                        413,
                        f"文件超过 {MAX_UPLOAD_BYTES // (1024 * 1024)}MB 上限，已拒绝",
                    )
                f.write(chunk)
    except HTTPException:
        raise

    try:
        from single_asset.data import read_frame
        df = read_frame(tmp)
    except Exception as ex:
        tmp.unlink(missing_ok=True)
        raise HTTPException(400, f"文件无法解析为数据表: {ex}")

    report = _validate_uploaded(df)
    if not report.get("ok"):
        # 两种口径都不可用：拒绝导入，附诊断报告
        tmp.unlink(missing_ok=True)
        raise HTTPException(
            400,
            {
                "detail": "数据校验未通过，已拒绝导入（该数据在挖掘时必然失败）",
                "report": report,
            },
        )
    # 校验通过：落盘并返回报告（含警告）
    tmp.replace(dest)
    return {
        "ok": True,
        "name": safe,
        "rows": len(df),
        "columns": [str(c) for c in df.columns],
        "report": report,
    }


@app.get("/api/data/validate")
def data_validate(name: str = "", mode: str = "auto"):
    """对已上传 / 示例数据做导入校验。

    mode=auto(默认) 双口径评估；mode=single|cross 只返回指定口径的诊断。
    """
    path = _resolve_data_path(name)
    try:
        from single_asset.data import read_frame
        from single_asset.validate import (
            validate_frame, validate_single, validate_cross,
        )
        df = read_frame(path)
        if mode == "single":
            return {"ok": True, "name": path.name, "mode": "single",
                    "result": validate_single(df)}
        if mode == "cross":
            return {"ok": True, "name": path.name, "mode": "cross",
                    "result": validate_cross(df)}
        return {"ok": True, "name": path.name, "mode": "auto",
                "report": validate_frame(df)}
    except HTTPException:
        raise
    except Exception as ex:
        raise HTTPException(400, f"校验失败: {ex}")


@app.post("/api/data/generate")
def data_generate(req: GenerateDataRequest):
    import numpy as np
    import pandas as pd
    np.random.seed(req.seed)
    n = req.n_days
    dates = pd.bdate_range(req.start, periods=n)
    ret = np.random.normal(req.drift, req.volatility, n)
    close = req.start_price * np.exp(np.cumsum(ret))
    open_ = close * (1 + np.random.normal(0, req.open_noise, n))
    high = np.maximum(open_, close) * (1 + np.abs(np.random.normal(0, req.hl_noise, n)))
    low = np.minimum(open_, close) * (1 - np.abs(np.random.normal(0, req.hl_noise, n)))
    volume = np.random.lognormal(req.volume_mu, req.volume_sigma, n)
    df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "open": open_, "high": high, "low": low,
        "close": close, "volume": volume, "vwap": (high + low + close) / 3,
    })
    name = Path(req.filename).name  # 纵深防御：即使 validator 被绕过也只取纯文件名
    if req.fmt == "parquet":
        if not name.endswith(".parquet"):
            name = name.rsplit(".", 1)[0] + ".parquet"
        dest = DATA_DIR / name
        df.to_parquet(dest, index=False)
    else:
        if not name.endswith(".csv"):
            name = name.rsplit(".", 1)[0] + ".csv"
        dest = DATA_DIR / name
        df.to_csv(dest, index=False)
    report = _validate_uploaded(df)
    return {"ok": True, "name": name, "rows": n,
            "columns": list(df.columns), "report": report}


@app.post("/api/data/fuyao/search")
def data_fuyao_search(req: FuyaoSearchRequest):
    """标的检索：按名称 / 代码解析 thscode，供前端下拉选择。

    q 与 API Key 均由前端本次 POST 传入，key 不进 URL；后端不读任何环境变量。
    """
    if not req.q or not req.q.strip():
        return {"ok": True, "items": []}
    key = fuyao_client.normalize_api_key(req.api_key)
    if key is None:
        raise HTTPException(400, "未配置 API Key：请在页面填入后重试（本次使用，不会保存）")
    try:
        items = fuyao_client.search_tickers(req.q, key, limit=req.limit)
        return {"ok": True, "items": items}
    except fuyao_client.FuyaoError as ex:
        raise HTTPException(400, str(ex))
    except Exception as ex:  # noqa: BLE001
        raise HTTPException(400, f"标的检索失败: {type(ex).__name__}: {ex}")


@app.post("/api/data/fuyao/fetch")
def data_fuyao_fetch(req: FuyaoFetchRequest):
    """拉取同花顺 fuyao 历史 K 线 -> 标准 OHLCV -> 校验 -> 落 DATA_DIR。"""
    import pandas as pd
    key = fuyao_client.normalize_api_key(req.api_key)
    if key is None:
        raise HTTPException(400, "未配置 API Key：请在页面填入后重试（本次使用，不会保存）")
    try:
        rows = fuyao_client.fetch_ohlcv(
            req.thscode, req.start, req.end, key,
            adjust=req.adjust, interval=req.interval,
        )
    except fuyao_client.FuyaoError as ex:
        raise HTTPException(400, str(ex))
    except Exception as ex:  # noqa: BLE001
        raise HTTPException(400, f"K 线拉取失败: {type(ex).__name__}: {ex}")

    df = pd.DataFrame(rows)
    # 日期列统一字符串，避免 parquet 读取后类型漂移
    df["date"] = df["date"].astype(str)
    report = _validate_uploaded(df)
    name = req.filename
    if req.fmt == "parquet":
        if not name.endswith(".parquet"):
            name = name.rsplit(".", 1)[0] + ".parquet"
        dest = DATA_DIR / name
        df.to_parquet(dest, index=False)
    else:
        if not name.endswith(".csv"):
            name = name.rsplit(".", 1)[0] + ".csv"
        dest = DATA_DIR / name
        df.to_csv(dest, index=False)
    return {
        "ok": True, "name": name,
        "thscode": req.thscode, "adjust": req.adjust, "interval": req.interval,
        "start": req.start, "end": req.end,
        "rows": len(df), "columns": list(df.columns), "report": report,
    }


@app.get("/api/data/preview")
def data_preview(name: str = "", rows: int = 30):
    path = _resolve_data_path(name)
    try:
        from single_asset.data import read_frame
        df = read_frame(path)
        head = df.head(rows).copy()
        # 日期列转字符串
        for c in head.columns:
            if "date" in str(c).lower():
                head[c] = head[c].astype(str)
        return {
            "ok": True,
            "name": path.name,
            "total_rows": len(df),
            "columns": [str(c) for c in df.columns],
            "rows": json.loads(head.to_json(orient="records", date_format="iso")),
        }
    except Exception as ex:
        raise HTTPException(400, f"预览失败: {ex}")


# ===========================================================================
# 4. 训练任务（异步子进程 + 进度日志）
# ===========================================================================
TASKS: Dict[str, Dict[str, Any]] = {}


def _restore_tasks():
    for p in TASKS_DIR.glob("*.json"):
        try:
            d = json.loads(p.read_text())
            # 服务重启后，上次仍在 running/queued 的任务其子进程已随旧进程消亡。
            # 若不处理会变成"僵尸任务"：前端永远轮询 running，且 pid 已失效无法 stop。
            if d.get("status") in ("running", "queued"):
                d["status"] = "interrupted"
                d["error"] = "服务重启导致任务中断，请重新发起训练"
                d["finished_at"] = d.get("finished_at") or datetime.now().isoformat()
            TASKS[d["id"]] = d
        except Exception:
            pass


_restore_tasks()


def _auto_split_dates(data_path: str) -> tuple:
    """按数据实际日期做 80/20 时间切分，返回 (train_end, oos_start)。"""
    import pandas as pd
    from single_asset.data import read_frame
    df = read_frame(data_path)
    if "date" in df.columns:
        dates = pd.to_datetime(df["date"]).sort_values()
    else:
        dates = pd.to_datetime(df.index).sort_values()
    n = len(dates)
    split = max(60, int(n * 0.8))
    train_end = dates.iloc[split - 1].strftime("%Y-%m-%d")
    oos_start = dates.iloc[split].strftime("%Y-%m-%d") if split < n else train_end
    return train_end, oos_start


def _resolve_split(data_path: str, train_end: str, oos_start: str) -> tuple:
    """若用户指定的切分日期超出数据范围，自动改用数据内 80/20 切分。"""
    try:
        import pandas as pd
        from single_asset.data import read_frame
        df = read_frame(data_path)
        if "date" in df.columns:
            dates = pd.to_datetime(df["date"])
        else:
            dates = pd.to_datetime(df.index)
        max_date = dates.max()
        oos_dt = pd.to_datetime(oos_start)
        train_dt = pd.to_datetime(train_end)
        # oos 起点必须早于数据末尾，且 train 终点不能晚于 oos 起点
        if oos_dt >= max_date or train_dt >= oos_dt:
            return _auto_split_dates(data_path)
    except Exception:
        pass
    return train_end, oos_start


def _param_env(method_key: str, params: Dict[str, Any]) -> Dict[str, str]:
    """为训练子进程注入环境变量。

    所有方法统一注入全局配置（config.py 读取），保证前端 Settings 的设置真实生效。
    所有方法统一走命令行传参，不再需要各方法专用环境变量。
    LLM 方法的 API key 改为环境变量注入，避免明文出现在命令行。
    """
    env: Dict[str, str] = config_store.config_to_env()
    if method_key == "llm_only":
        if params.get("llm_api_key"):
            env["AG_LLM_API_KEY"] = str(params["llm_api_key"])
        if params.get("llm_api_base"):
            env["AG_LLM_API_BASE"] = str(params["llm_api_base"])
    return env


def _policy_args(params: Dict[str, Any]) -> List[str]:
    """把策略网络(换脑子)+因子池相关参数转成命令行参数，供 RL 方法（单一方法、多种换脑子网络）共用。"""
    return [
        "--policy", str(params.get("policy", "lstm")),
        "--n_layers", str(params.get("n_layers", 2)),
        "--d_model", str(params.get("d_model", 128)),
        "--n_head", str(params.get("n_head", 4)),
        "--d_ffn", str(params.get("d_ffn", 256)),
        "--dropout", str(params.get("dropout", 0.1)),
        "--pool_mode", str(params.get("pool_mode", "masked")),
        "--pool_type", str(params.get("pool_type", "mse")),
        "--l1_alpha", str(params.get("l1_alpha", 0.005)),
    ]


def _ppo_args(params: Dict[str, Any]) -> List[str]:
    """PPO 优化器超参 + RL 性能开关（原来写死在脚本里）。"""
    return [
        "--gamma", str(params.get("gamma", 1.0)),
        "--ent_coef", str(params.get("ent_coef", 0.01)),
        "--batch_size", str(int(params.get("batch_size", 128))),
        # RL 性能：intra-op 线程上限（4 是实测拐点）+ 完整模型保存频率
        "--torch_threads", str(int(params.get("torch_threads", 4))),
        "--save_freq", str(int(params.get("save_freq", 1))),
    ]


def _resolve_single_data(params: Dict[str, Any]) -> str:
    """把前端传入的数据名解析成磁盘路径；空则用示例数据。复用统一解析器，兼容 demo/上传目录。"""
    data = str(params.get("data") or "").strip()
    try:
        return str(_resolve_data_path(data))
    except HTTPException:
        # 允许前端直接填一个尚未落盘的路径（让子进程自己报错）
        return data


# 单标的公共参数 -> 命令行 flag（single_asset.train 与 all_methods 共用同一套命名）
def _single_asset_args(params: Dict[str, Any], resolve_split: bool = True) -> List[str]:
    data = _resolve_single_data(params)
    if resolve_split:
        train_end, oos_start = _resolve_split(
            data,
            str(params.get("train_end", "") or ""),
            str(params.get("oos_start", "") or ""),
        )
    else:
        train_end = str(params.get("train_end", "") or "")
        oos_start = str(params.get("oos_start", "") or "")
    args = [
        "--data", data,
        "--mode", str(params.get("mode", "single") or "single"),
        "--min_stocks", str(params.get("min_stocks", 5)),
        "--target_horizon", str(params.get("target_horizon", 5)),
        "--pool_capacity", str(params.get("pool_capacity", 10)),
        "--steps", str(params.get("steps", 2000)),
        "--device", str(params.get("device", "cpu")),
        "--train_end", train_end,
        "--oos_start", oos_start,
        "--seed", str(params.get("seed", 0)),
        "--pool_type", str(params.get("pool_type", "mse")),
        "--l1_alpha", str(params.get("l1_alpha", 0.005)),
        "--ic_lower_bound", str(params.get("ic_lower_bound", 0.0)),
        "--max_backtrack_days", str(int(params.get("max_backtrack_days", 60))),
        "--save_dir", str(params.get("save_dir", "./out/single_asset")),
    ]
    if params.get("rank_ic"):
        args.append("--rank_ic")
    return args


def _build_command(method_key: str, params: Dict[str, Any]) -> List[str]:
    m = next((x for x in CATALOG["methods"] if x["key"] == method_key), None)
    if not m:
        raise HTTPException(400, f"未知方法: {method_key}")
    py = sys.executable

    if method_key == "single_asset_rl":
        return [py, "-m", "single_asset.train"] + _single_asset_args(params) \
            + _policy_args(params) + _ppo_args(params)

    # Alpha158 + LightGBM 强监督学习基线：手工因子+GBDT，与挖掘方法比样本外 IC
    if method_key == "alpha158_lgbm":
        mode = str(params.get("mode", "single") or "single")
        data = _resolve_single_data(params)
        cmd = [py, "-m", "single_asset.alpha158_lgbm", "--mode", mode,
               "--data", data,
               "--target_horizon", str(params.get("target_horizon", 5)),
               "--train_end", str(params.get("train_end", "") or ""),
               "--oos_start", str(params.get("oos_start", "") or ""),
               "--num_leaves", str(params.get("num_leaves", 31)),
               "--learning_rate", str(params.get("learning_rate", 0.05)),
               "--n_estimators", str(params.get("n_estimators", 200)),
               "--max_depth", str(int(params.get("max_depth", -1))),
               "--min_child_samples", str(params.get("min_child_samples", 20)),
               "--subsample", str(params.get("subsample", 1.0)),
               "--colsample_bytree", str(params.get("colsample_bytree", 1.0)),
               "--reg_lambda", str(params.get("reg_lambda", 0.0)),
               "--reg_alpha", str(params.get("reg_alpha", 0.0)),
               "--random_state", str(params.get("random_state", 0)),
               "--save_dir", str(params.get("save_dir", "./out/single_asset"))]
        if params.get("rank_ic"):
            cmd.append("--rank_ic")
        if mode == "single":
            cmd += [
                "--max_backtrack_days", str(int(params.get("max_backtrack_days", 60))),
                "--ic_period", str(params.get("ic_period", 20)),
            ]
        else:  # cross
            cmd += ["--min_stocks", str(params.get("min_stocks", 5))]
        return cmd

    # Naive 买入持有基线：OOS 起点买入后不动，用收益/夏普/回撤作为"不折腾"下限
    if method_key == "naive":
        return [py, "-m", "single_asset.naive_baseline",
                "--mode", str(params.get("mode", "single") or "single"),
                "--data", _resolve_single_data(params),
                "--target_horizon", str(int(params.get("target_horizon", 5))),
                "--train_end", str(params.get("train_end", "") or ""),
                "--oos_start", str(params.get("oos_start", "") or ""),
                "--save_dir", str(params.get("save_dir", "./out/single_asset"))]

    # GP / LLM 走 single_asset.all_methods（官方 gplearn 的 GP + LLM 迭代），
    # 共享单标的/横截面 IC/因子池。RL 与 Alpha158+LGBM 各有独立入口。
    if method_key in ("gp", "llm_only"):
        method_flag = {"gp": "gp", "llm_only": "llm"}[method_key]
        cmd = [py, "-m", "single_asset.all_methods", "--method", method_flag] \
            + _single_asset_args(params, resolve_split=False)
        if method_key == "gp":
            cmd += [
                "--population_size", str(params.get("population_size", 100)),
                "--tournament_size", str(params.get("tournament_size", 20)),
                "--init_depth_min", str(params.get("init_depth_min", 1)),
                "--init_depth_max", str(params.get("init_depth_max", 3)),
                "--p_crossover", str(params.get("p_crossover", 0.7)),
                "--p_subtree_mutation", str(params.get("p_subtree_mutation", 0.1)),
                "--p_hoist_mutation", str(params.get("p_hoist_mutation", 0.1)),
                "--p_point_mutation", str(params.get("p_point_mutation", 0.1)),
                "--p_point_replace", str(params.get("p_point_replace", 0.05)),
                "--parsimony_coefficient", str(params.get("parsimony_coefficient", 0.001)),
                "--feature_windows", str(params.get("feature_windows", "5,10,20,30,60")),
            ]
        elif method_key == "llm_only":
            cmd += [
                "--n_updates", str(params.get("n_updates", 20)),
                "--n_replace", str(params.get("n_replace", 3)),
                "--llm_api_base", str(params.get("llm_api_base", "")),
                "--llm_model", str(params.get("llm_model", "gpt-3.5-turbo")),
            ]
            # API key 只走环境变量注入，不进命令行（避免明文）；引擎从 AG_LLM_API_KEY 读取
        return cmd
    raise HTTPException(400, f"未实现命令构建: {method_key}")


def _run_task(task_id: str, cmd: List[str], env_overrides: Dict[str, str] = None):
    """在线程中启动子进程，实时读日志，更新任务状态。"""
    task = TASKS[task_id]
    log_path = TASKS_DIR / f"{task_id}.log"
    try:
        task["status"] = "running"
        task["started_at"] = datetime.now().isoformat()
        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        # 方法专用敏感配置（如 LLM API key）通过环境变量注入子进程
        for k, v in (env_overrides or {}).items():
            env[k] = str(v)
        env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.Popen(
            cmd, cwd=str(REPO_ROOT), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        task["pid"] = proc.pid
        lines = []
        entries = []  # 结构化日志条目（级别/时间戳/阶段/耗时），供前端着色
        with open(log_path, "w") as lf:
            for line in proc.stdout:
                lf.write(line)
                lf.flush()
                lines.append(line.rstrip())
                if len(lines) > 500:
                    lines = lines[-500:]
                task["log"] = lines[-80:]
                # ★ 结构化解析：每行日志解析为 {level, stage, msg, ts, elapsed_ms}
                entry = parse_log_line(line)
                entries.append(entry)
                if len(entries) > 500:
                    entries = entries[-500:]
                task["log_entries"] = entries[-80:]
                # 解析进度: 形如 "2000/100000" 或 "num_timesteps=xxxx"
                for token in line.replace("=", " ").split():
                    if "/" in token:
                        a, b = token.split("/", 1)
                        if a.isdigit() and b.isdigit() and int(b) > 0:
                            task["progress"] = min(100, round(int(a) / int(b) * 100, 1))
        rc = proc.wait()
        task["returncode"] = rc
        # 竞态防护：train_stop 可能已把状态置为 stopped 并设 stop_requested。
        # 子进程收到 SIGTERM 后 wait() 返回，此处不得再用 rc 覆盖 stopped。
        if task.get("stop_requested"):
            task["status"] = "stopped"
        else:
            task["status"] = "done" if rc == 0 else "failed"
        if rc != 0 and not task.get("stop_requested"):
            # 从尾部往前找真正的异常行（Traceback 最后一行通常是 "SomeError: message"），
            # 避免只拿到 "exit code 1" 这类无诊断价值的信息
            err_line = f"exit code {rc}"
            for line in reversed(lines):
                stripped = line.strip()
                if stripped and not stripped.startswith(("Traceback", "  File ", "During handling")):
                    err_line = stripped[:300]
                    break
            task["error"] = err_line
        task["finished_at"] = datetime.now().isoformat()
    except Exception as ex:
        task["status"] = "failed"
        task["error"] = f"{type(ex).__name__}: {ex}"
        task["log"] = [traceback.format_exc()[-500:]]
    finally:
        task["progress"] = 100 if task["status"] == "done" else task.get("progress", 0)
        (TASKS_DIR / f"{task_id}.json").write_text(json.dumps(task, ensure_ascii=False, indent=2))


@app.post("/api/train/start")
def train_start(req: TrainRequest):
    cmd = _build_command(req.method, req.params)
    if req.dry_run:
        env_overrides = _param_env(req.method, req.params)
        return {"ok": True, "dry_run": True, "command": " ".join(cmd),
                "env": env_overrides}
    task_id = datetime.now().strftime("%Y%m%d%H%M%S") + "_" + uuid.uuid4().hex[:6]
    task = {
        "id": task_id,
        "method": req.method,
        "method_name": next((m["name"] for m in CATALOG["methods"] if m["key"] == req.method), req.method),
        "params": req.params,
        "command": " ".join(cmd),
        "status": "queued",
        "progress": 0.0,
        "log": [],
        "created_at": datetime.now().isoformat(),
    }
    TASKS[task_id] = task
    (TASKS_DIR / f"{task_id}.json").write_text(json.dumps(task, ensure_ascii=False, indent=2))
    env_overrides = _param_env(req.method, req.params)
    t = threading.Thread(target=_run_task, args=(task_id, cmd, env_overrides), daemon=True)
    t.start()
    return {"ok": True, "task_id": task_id, "command": task["command"]}


@app.get("/api/train/list")
def train_list():
    items = sorted(TASKS.values(), key=lambda x: x.get("created_at", ""), reverse=True)
    return {"items": [{k: v for k, v in t.items() if k != "log"} for t in items]}


@app.get("/api/train/status/{task_id}")
def train_status(task_id: str):
    task = TASKS.get(task_id)
    if not task:
        raise HTTPException(404, "任务不存在")
    return task


@app.get("/api/train/log/{task_id}")
def train_log_download(task_id: str):
    """下载完整任务日志（前端"一键下载 .log"用）。

    task_id 由服务端生成（日期+hex），仍做纯文件名校验防路径遍历；
    优先读内存中的 TASKS，否则从 TASKS_DIR 恢复的历史任务 JSON 兜底。
    """
    if not task_id or task_id in (".", "..") or "/" in task_id or "\\" in task_id:
        raise HTTPException(400, "非法任务 ID")
    log_path = TASKS_DIR / f"{task_id}.log"
    if not log_path.exists() or log_path.parent.resolve() != TASKS_DIR.resolve():
        raise HTTPException(404, "日志不存在")
    from fastapi.responses import PlainTextResponse
    content = log_path.read_text(encoding="utf-8", errors="replace")
    return PlainTextResponse(
        content,
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{task_id}.log"'},
    )


@app.post("/api/train/stop/{task_id}")
def train_stop(task_id: str):
    task = TASKS.get(task_id)
    if not task:
        raise HTTPException(404, "任务不存在")
    pid = task.get("pid")
    if pid and task["status"] == "running":
        # 先置标志：即使 kill 竞态失败或子进程刚好退出，_run_task 也不会用 rc 覆盖 stopped。
        task["stop_requested"] = True
        task["status"] = "stopped"
        task["finished_at"] = datetime.now().isoformat()
        try:
            os.kill(pid, 15)
        except ProcessLookupError:
            pass  # 进程已自然退出，状态仍为 stopped，符合用户意图
        except Exception as ex:
            raise HTTPException(400, f"停止失败: {ex}")
    return {"ok": True, "status": task["status"]}


# ===========================================================================
# 5. 因子池结果
# ===========================================================================
@app.get("/api/pool/list")
def pool_list():
    items = []
    if OUT_DIR.exists():
        # 三类产物：挖掘因子池 *_pool.json + 强基线 alpha158_lgbm_*.json + Naive naive_*.json
        # 两类基线都是"要超越/要跑赢的目标"，必须与因子池一同展示。
        seen: set[str] = set()
        candidates = (list(OUT_DIR.rglob("*_pool.json"))
                      + list(OUT_DIR.rglob("alpha158_lgbm_*.json"))
                      + list(OUT_DIR.rglob("naive_*.json")))
        for p in sorted(candidates):
            if str(p) in seen:
                continue
            seen.add(str(p))
            try:
                d = json.loads(p.read_text())
                is_baseline = (p.name.startswith("alpha158_lgbm_") or p.name.startswith("naive_")
                               or ("top_features" in d and "exprs" not in d))
                metric_label = "IC"
                # 真实收益/回撤：挖掘池与 LGBM 新产物落盘在 trade_metrics；
                # Naive 落在顶层；旧产物无该字段时为 None，前端显示「—」而非编造。
                tm = d.get("trade_metrics") or {}
                is_naive = d.get("method") == "naive"
                total_return = d.get("total_return", tm.get("total_return"))
                max_drawdown = d.get("max_drawdown", tm.get("max_drawdown"))
                if is_baseline:
                    if is_naive:
                        # Naive 恒定信号 IC=0，用年化收益作为展示指标，避免误读成 IC
                        size = int(d.get("n_points", 0))
                        best_ic = d.get("annual_return")
                        metric_label = "年化收益"
                    else:
                        size = len(d.get("top_features", []))
                        best_ic = d.get("oos_ic")
                    kind = "baseline"
                else:
                    exprs = d.get("exprs", [])
                    size = len(exprs)
                    best_ic = d.get("best_ic_ret")
                    kind = "pool"
                items.append({
                    "path": str(p),
                    "name": p.name,
                    "size": size,
                    "best_ic": _fmt_num(best_ic),
                    "total_return": _fmt_num(total_return),
                    "max_drawdown": _fmt_num(max_drawdown),
                    "modified": datetime.fromtimestamp(p.stat().st_mtime).isoformat(),
                    "kind": kind,
                    "method": d.get("method"),
                    "metric_label": metric_label,
                })
            except Exception:
                pass
    # 若无真实产物，提供一个内置示例池，保证前端有内容展示
    if not items:
        demo = _ensure_demo_pool()
        items.append({
            "path": str(demo), "name": demo.name, "size": 5,
            "best_ic": 0.1432, "modified": datetime.now().isoformat(), "demo": True,
            "kind": "pool", "method": "demo", "metric_label": "IC",
            "total_return": 0.1842, "max_drawdown": -0.0831,  # 示例值，随 demo 池配套
        })
    return {"items": sorted(items, key=lambda x: x["modified"], reverse=True)}


@app.get("/api/pool/detail")
def pool_detail(path: str):
    p = Path(path)
    if not p.exists():
        raise HTTPException(404, "因子池文件不存在")
    try:
        d = json.loads(p.read_text())
    except Exception as ex:
        raise HTTPException(400, f"读取失败: {ex}")
    exprs = d.get("exprs", [])
    weights = d.get("weights", [])
    ics = d.get("ics_ret", [])
    rows = []
    if exprs:
        for i, e in enumerate(exprs):
            rows.append({
                "index": i,
                "expr": str(e),
                "weight": _fmt_num(weights[i], 5) if i < len(weights) else None,
                "ic": _fmt_num(ics[i], 4) if i < len(ics) else None,
            })
        kind = "pool"
        best_ic = d.get("best_ic_ret")
        eval_cnt = d.get("eval_cnt")
    elif "top_features" in d:
        # Alpha158+LGBM 基线：无表达式池，用特征重要性作为明细展示
        kind = "baseline"
        best_ic = d.get("oos_ic")
        eval_cnt = d.get("n_oos")
        for i, item in enumerate(d.get("top_features", [])):
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                fname, imp = item[0], item[1]
            elif isinstance(item, dict):
                fname = item.get("feature") or item.get("name")
                imp = item.get("importance") or item.get("weight")
            else:
                continue
            rows.append({"index": i, "expr": str(fname), "weight": _fmt_num(imp, 5), "ic": None})
    elif d.get("method") == "naive":
        # Naive 买入持有基线：无表达式、无特征重要性，恒定信号 IC=0。
        # 用收益/风险指标作为明细行展示，避免点进去一片空白或误标成 IC。
        kind = "baseline"
        best_ic = None  # 恒定信号无 IC 可比，不填充 best_ic 以免被当成 IC
        eval_cnt = d.get("n_oos") or d.get("n_oos_days")
        metric_rows = [
            ("累计收益 total_return", d.get("total_return")),
            ("年化收益 annual_return", d.get("annual_return")),
            ("年化波动 annual_vol", d.get("annual_vol")),
            ("夏普比率 sharpe", d.get("sharpe")),
            ("最大回撤 max_drawdown", d.get("max_drawdown")),
        ]
        for i, (label, val) in enumerate(metric_rows):
            rows.append({"index": i, "expr": label, "weight": _fmt_num(val, 5), "ic": None})
    else:
        kind = "unknown"
        best_ic = d.get("best_ic_ret")
        eval_cnt = d.get("eval_cnt")
    tm = d.get("trade_metrics") or {}
    # Naive 收益/回撤在顶层，其它方法在 trade_metrics；统一取出供前端展示。
    detail_total = d.get("total_return", tm.get("total_return"))
    detail_mdd = d.get("max_drawdown", tm.get("max_drawdown"))
    detail_sharpe = d.get("sharpe", tm.get("sharpe"))
    detail_annual = d.get("annual_return", tm.get("annual_return"))
    return {
        "name": p.name,
        "kind": kind,
        "method": d.get("method"),
        "best_ic": _fmt_num(best_ic),
        "metric_label": "年化收益" if d.get("method") == "naive" else "IC",
        "note": d.get("compare_note"),
        "eval_cnt": eval_cnt,
        "trade_metrics": {
            "total_return": _fmt_num(detail_total),
            "max_drawdown": _fmt_num(detail_mdd),
            "sharpe": _fmt_num(detail_sharpe),
            "annual_return": _fmt_num(detail_annual),
        },
        "rows": rows,
    }


def _ensure_demo_pool() -> Path:
    path = DEMO_DIR / "demo_pool.json"
    if path.exists():
        return path
    demo = {
        "exprs": [
            "Ref($close,20) / $close - 1",
            "Div($volume, Mean($volume,20))",
            "Std($close,20)",
            "Corr($close,$volume,20)",
            "Div($close, Mean($close,10)) - 1",
        ],
        "weights": [0.6123, -0.2841, 0.1934, 0.1477, -0.0821],
        "ics_ret": [0.1421, 0.0987, 0.0765, 0.0654, 0.0512],
        "best_ic_ret": 0.1432,
        "eval_cnt": 84213,
        "trade_metrics": {"total_return": 0.1842, "max_drawdown": -0.0831,
                          "annual_return": 0.1842, "sharpe": 1.12, "win_rate": 0.53},
        "method": "demo",
    }
    path.write_text(json.dumps(demo, ensure_ascii=False, indent=2))
    return path


# ===========================================================================
# 6. 回测
# ===========================================================================
@app.post("/api/backtest/run")
def backtest_run(req: BacktestRequest):
    """
    单标的简化回测（择时）：信号 = 表达式值 → 标准化 → 持仓权重。
    返回净值曲线与风险指标。
    """
    tracer = StageTracer()
    try:
        import numpy as np
        import torch
        from single_asset.data import load_data
        from single_asset.calculator import TimeSeriesAlphaCalculator
        from alphagen.data.expression import Feature, Ref
        from alphagen.data.feature_type import FeatureType

        path = _resolve_data_path(req.data)
        tracer.mark("resolve_data", f"data={req.data or 'demo'}")
        data = load_data(str(path), max_backtrack_days=60, max_future_days=30, device=torch.device("cpu"))
        tracer.mark("load_data", f"n_days={data.n_days} n_stocks={data.n_stocks}")
        close_f = Feature(FeatureType.CLOSE)
        target = Ref(close_f, -1) / close_f - 1.0
        calc = TimeSeriesAlphaCalculator(data, target=target)

        expr_used = req.expression.strip()
        if expr_used:
            e = _make_parser().parse(expr_used)
        else:
            e = Ref(close_f, 20) / close_f - 1.0
            expr_used = str(e)
        tracer.mark("parse_expression", expr_used[:120])
        sig = calc.evaluate_alpha(e).detach().cpu().numpy().reshape(-1)
        tracer.mark("evaluate_signal", f"signal_len={len(sig)}")

        ret = target.evaluate(data).detach().cpu().numpy().reshape(-1)
        n = min(len(sig), len(ret))
        sig, ret = sig[:n], ret[:n]
        # 信号→仓位：z-score 截断到 [-z_clip,z_clip]，tanh 映射为 [-1,1]
        z_clip = float(req.params.get("z_clip", 3.0))
        s = (sig - np.nanmean(sig)) / (np.nanstd(sig) + 1e-9)
        pos = np.tanh(np.clip(s, -z_clip, z_clip))
        pos = np.nan_to_num(pos)
        ret = np.nan_to_num(ret)
        tracer.mark("signal_to_position", f"z_clip={z_clip} n={n}")

        open_cost = float(req.params.get("open_cost", 0.0015))
        close_cost = float(req.params.get("close_cost", 0.0015))
        turnover = np.abs(np.diff(np.concatenate([[0], pos])))
        cost = turnover * (open_cost + close_cost)
        strat_ret = pos * ret - cost
        tracer.mark("apply_cost", f"open={open_cost} close={close_cost}")

        equity = np.cumprod(1 + strat_ret)
        bench = np.cumprod(1 + ret)
        # 指标
        ann = int(req.params.get("ann", 252))
        sharpe = float(np.mean(strat_ret) / (np.std(strat_ret) + 1e-9) * ann ** 0.5)
        total_return = float(equity[-1] - 1)
        # 负数的小数幂会产生复数（如 -0.05 ** 0.21），float() 抛 TypeError。
        # 极端亏损/脏数据下 equity 可能 <= 0，钳到 0 表示"本金亏光"，年化 -100%。
        final_equity = max(float(equity[-1]), 0.0)
        annual_return = float(final_equity ** (ann / max(n, 1)) - 1)
        drawdown = equity / np.maximum.accumulate(equity) - 1
        max_dd = float(drawdown.min())
        metrics = {
            "sharpe": _fmt_num(sharpe, 3),
            "annual_return": _fmt_num(annual_return, 4),
            "total_return": _fmt_num(total_return, 4),
            "max_drawdown": _fmt_num(max_dd, 4),
            "win_rate": _fmt_num(float((strat_ret > 0).mean()), 4),
        }
        tracer.mark("compute_metrics", str(metrics))
        trace = make_trace(
            expression=expr_used, n_days=n, signal=sig, pos=pos,
            turnover=turnover, cost=cost, strat_ret=strat_ret, metrics=metrics,
            z_clip=z_clip, open_cost=open_cost, close_cost=close_cost, ann=ann,
            events=tracer.dump(),
        )
        logs = [f"[{e['stage']}] +{e['step_ms']}ms  {e['detail']}" for e in tracer.dump()]
        step = max(1, n // 160)
        return {
            "ok": True,
            "n_days": n,
            "metrics": metrics,
            "equity": [_fmt_num(float(x), 4) for x in equity[::step]],
            "benchmark": [_fmt_num(float(x), 4) for x in bench[::step]],
            "logs": logs,
            "trace": trace,
        }
    except Exception as ex:
        return {"ok": False, "error": f"{type(ex).__name__}: {ex}",
                "trace": traceback.format_exc()[-800:], "logs": [f"[ERROR] {ex}"]}


# ===========================================================================
# 7. 方法对比（内置参考指标 + 本地结果合并）
# ===========================================================================
@app.get("/api/methods/compare")
def methods_compare():
    # 所有方法现均支持单标的（共享同一套数据/时序IC/因子池），无需 Qlib。
    # 参考 IC 区间仅用于方法特性对比（示意），实际结果以后端训练产物为准。
    return {
        "note": "★ 方法分两类：挖掘方法（RL / GP / LLM，自动产出新因子表达式）与基线方法（Alpha158+LightGBM / Naive 买入持有，用于对照，不挖新因子）。基线不是代码意义上的基类，而是实验里的 benchmark：Alpha158+LGBM 是需超越的强基线，Naive 是『买入后一直不动』的收益下限。全部方法支持单标的与横截面 long 面板双口径，挖掘方法与 Alpha158+LGBM 共用同一目标(close[t+h]/close[t]-1)与同一 IC 函数，样本外 IC 可直接横向比较；Naive 恒定信号 IC 恒为 0，仅用收益/夏普/回撤对照。GP 用官方 gplearn。用 --mode single|cross 切换口径。IC/RankIC/总收益率/最大回撤均为内置示意值，仅用于特性对比；各方法训练产物（pool.json / alpha158_lgbm_*.json / naive_*.json）已落盘样本外真实收益/回撤，可在「因子池」页查看真实值。",
        "items": [
            {"method": "RL (PPO) 强化学习", "tag": "single_asset", "category": "mining", "ic": 0.1345, "rank_ic": 0.1644, "total_return": 0.2310, "max_drawdown": -0.0921, "speed": "中", "needs_qlib": False, "single_asset": True, "cross_section": True, "is_baseline": False, "color": "#2563eb"},
            {"method": "GP 遗传规划 (官方 gplearn)", "tag": "gp", "category": "mining", "ic": 0.0312, "rank_ic": 0.0388, "total_return": 0.0876, "max_drawdown": -0.1340, "speed": "快", "needs_qlib": False, "single_asset": True, "cross_section": True, "is_baseline": False, "color": "#ea580c"},
            {"method": "纯 LLM 迭代", "tag": "llm", "category": "mining", "ic": 0.0612, "rank_ic": 0.0703, "total_return": 0.1425, "max_drawdown": -0.1180, "speed": "慢", "needs_qlib": False, "single_asset": True, "cross_section": True, "is_baseline": False, "color": "#0891b2"},
            {"method": "Alpha158 + LightGBM ★基线", "tag": "alpha158_lgbm", "category": "baseline", "ic": 0.1200, "rank_ic": 0.0922, "total_return": 0.1842, "max_drawdown": -0.0831, "speed": "快", "needs_qlib": False, "single_asset": True, "cross_section": True, "is_baseline": True, "color": "#c2410c"},
            {"method": "Naive 买入持有 ★基线", "tag": "naive", "category": "baseline", "ic": 0.0, "rank_ic": 0.0, "total_return": 0.1150, "max_drawdown": -0.1600, "speed": "快", "needs_qlib": False, "single_asset": True, "cross_section": True, "is_baseline": True, "color": "#64748b"},
        ],
    }


# ===========================================================================
# 8. 静态托管前端（构建后）
# ===========================================================================
FRONTEND_DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if FRONTEND_DIST.exists():
    from fastapi.staticfiles import StaticFiles
    from fastapi.responses import FileResponse

    # 静态资源（JS/CSS/图片）走 /assets 挂载
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")

    # SPA fallback：所有非 /api 路径都返回 index.html，前端路由自行处理，
    # 这样 /mining、/settings 等子路由可直接访问或刷新而不 404。
    @app.get("/{full_path:path}")
    def spa_fallback(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(404, "Not Found")
        index = FRONTEND_DIST / "index.html"
        if index.exists():
            return FileResponse(str(index))
        raise HTTPException(404, "前端未构建，请先执行 pnpm run build")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
