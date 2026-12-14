"""
数据导入校验（在入口拦截不规范数据）。

背景：旧版上传只做「能否 read_frame」，导致缺列 / 行数不足 / 非数值 / OHLC 异常 /
横截面标的不足等问题的数据能导入成功，却在真正挖掘时才崩溃——用户拿到的是一份
"导进来却挖不动"的数据。本模块按挖掘引擎的真实契约，在导入时给出结构化诊断：

    - errors   : 阻断级问题，导入后必定无法挖掘（拒绝或强制标注）
    - warnings : 提示级问题，能挖掘但可能影响质量（样本过少、少量缺失等）
    - stats    : 数据画像（行数、有效行、标的数、日期跨度等）
    - single / cross : 两种口径各自的可用性与问题清单

设计原则：
    1. 阈值与挖掘实际要求对齐：SingleAssetData/PanelData 要求有效行数 >
       max_backtrack_days + max_future_days（默认 60+30=90），否则 n_days<=0 抛错。
    2. 列名归一化复用 data.py 的 COLUMN_ALIASES 单一真相源。
    3. 纯函数、不写文件、不改数据，只产出报告，便于前端与 CLI 共用。
"""
from __future__ import annotations
from typing import Any, Dict, List
import numpy as np
import pandas as pd
import pandera.pandas as pa

from .data import COLUMN_ALIASES, REQUIRED_OHLCV

# ---------------------------------------------------------------------------
# pandera 官方 schema：作为 OHLCV 数值/范围校验的唯一引擎。
#   - coerce=True        : 无法解析的文本 -> NaN（等价于原 _numeric(errors=coerce)）
#   - Check(gt/ge 0)     : 价格为正、成交量非负
#   - Check(isfinite)    : 拦截 inf/-inf（避免被静默剔除）
#   - nullable=True      : NaN 不在此报错，交由后续"有效行数"统一评估
# 业务规则（OHLC 逻辑、恒定价、行数、面板覆盖率）不是 schema 可表达的，
# 仍用 pandas 实现（见下方 _check_ohlc_logic 等）。
# ---------------------------------------------------------------------------
# pandera Check 默认按 Series 级调用（element_wise=False），lambda 返回布尔
# Series；np.isfinite 天然逐元素生效，能精确定位 inf 所在行。
_FINITE_CHECK = pa.Check(lambda s: np.isfinite(s), name="finite")


def _build_ohlcv_schema(columns) -> pa.DataFrameSchema:
    checks_by_col: Dict[str, List[pa.Check]] = {}
    for col in REQUIRED_OHLCV:
        if col not in columns:
            continue
        checks = [_FINITE_CHECK]
        if col in {"open", "high", "low", "close"}:
            checks.append(pa.Check.gt(0))
        else:  # volume
            checks.append(pa.Check.ge(0))
        checks_by_col[col] = pa.Column(float, checks=checks, nullable=True, coerce=True)
    return pa.DataFrameSchema(checks_by_col, strict=False, name="ohlcv")

# 与挖掘/评估默认窗口一致：Ref(x,20d)/Mean(x,20d) 需要回看，target 用未来收益。
DEFAULT_BACKTRACK = 60
DEFAULT_FUTURE = 30
MIN_ROWS = DEFAULT_BACKTRACK + DEFAULT_FUTURE + 1  # 91：保证 n_days >= 1
RECOMMENDED_ROWS = 250  # 低于此值给出提示（能跑但样本偏少）


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """按共享别名表归一化列名（小写 + 别名），不校验、不补列。"""
    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]
    return out.rename(columns={c: COLUMN_ALIASES[c] for c in out.columns if c in COLUMN_ALIASES})


def _numeric(series: pd.Series) -> pd.Series:
    """宽容转数值：无法解析的字符串 -> NaN。"""
    return pd.to_numeric(series, errors="coerce")


def _check_numeric(df: pd.DataFrame, errors: List[str], warnings: List[str], stats: Dict) -> None:
    """用 pandera 官方 schema 检查 OHLCV 的数值可解析性与取值范围。

    pandera 以 lazy 模式收集全部失败 case，按 check 名称归类到：
      - coerce_dtype      -> non_numeric_cells（文本/空串等非数值）
      - finite            -> non_finite_cells（inf/-inf）
      - greater_than/ge   -> invalid_value_cells（价格≤0、成交量<0）
    coerce 失败会同时触发 dtype / 范围 check，这里只统计带有效 index 的
    逐单元格 case，并对同一 (列, 行) 去重，避免重复计数。
    """
    schema = _build_ohlcv_schema(df.columns)
    bad_cols: Dict[str, set] = {}
    nonfinite: Dict[str, set] = {}
    nonpos: Dict[str, set] = {}

    # 先独立统计非数值单元格：pandera coerce 会把它们转成 NaN，
    # 故从原始列用 to_numeric(errors="coerce") 反查更精确、不重复。
    for col in sorted(REQUIRED_OHLCV & set(df.columns)):
        coerced = pd.to_numeric(df[col], errors="coerce")
        raw_is_num = pd.to_numeric(df[col], errors="coerce").notna()
        # 原值非空但无法解析 -> non_numeric
        bad_mask = df[col].notna() & ~raw_is_num
        # 原始就已 NaN 的空值也计入“非数值”（挖掘时会被丢弃）
        nan_mask = df[col].isna()
        n_bad = int((bad_mask | nan_mask).sum())
        if n_bad:
            bad_cols[col] = set(np.flatnonzero((bad_mask | nan_mask).to_numpy()).tolist())

    try:
        schema.validate(df, lazy=True)
        failure_cases = None
    except pa.errors.SchemaErrors as exc:
        failure_cases = exc.failure_cases

    if failure_cases is not None and len(failure_cases):
        for _, row in failure_cases.iterrows():
            col = row.get("column")
            if col not in REQUIRED_OHLCV:
                continue
            idx = row.get("index")
            check = str(row.get("check", ""))
            if pd.isna(idx):
                continue  # dtype 级 case（如 'object'），非逐单元格，跳过
            pos = int(idx) if isinstance(idx, (int, np.integer)) else None
            if pos is None:
                continue
            if "finite" in check:
                nonfinite.setdefault(col, set()).add(pos)
            elif "greater_than" in check:
                nonpos.setdefault(col, set()).add(pos)

    stats["non_numeric_cells"] = {k: len(v) for k, v in sorted(bad_cols.items())}
    stats["non_finite_cells"] = {k: len(v) for k, v in sorted(nonfinite.items())}
    stats["invalid_value_cells"] = {k: len(v) for k, v in sorted(nonpos.items())}
    if stats["non_numeric_cells"]:
        detail = ", ".join(f"{k}:{v}个" for k, v in stats["non_numeric_cells"].items())
        errors.append(f"存在无法解析为数字的值（{detail}）；请清理文本/空字符串/千分位符号后重试")
    if stats["non_finite_cells"]:
        detail = ", ".join(f"{k}:{v}个" for k, v in stats["non_finite_cells"].items())
        errors.append(f"存在无穷大(inf)等非有限值（{detail}）；这些行会在挖掘时被丢弃，请检查数据源是否除零")
    if stats["invalid_value_cells"]:
        detail = ", ".join(f"{k}:{v}个" for k, v in stats["invalid_value_cells"].items())
        errors.append(f"价格必须为正、成交量必须非负（{detail}）；请检查数据源")


def _check_ohlc_logic(df: pd.DataFrame, warnings: List[str], stats: Dict) -> None:
    """检查 high >= max(open,close) / low <= min(open,close) 的常识约束。"""
    need = {"open", "high", "low", "close"}
    if not need.issubset(df.columns):
        return
    o, h, l, c = (_numeric(df[x]) for x in ("open", "high", "low", "close"))
    valid = o.notna() & h.notna() & l.notna() & c.notna()
    hi_bad = int((h[valid] < np.maximum(o[valid], c[valid]) - 1e-6).sum())
    lo_bad = int((l[valid] > np.minimum(o[valid], c[valid]) + 1e-6).sum())
    n_ohlc_bad = hi_bad + lo_bad
    stats["ohlc_inconsistent_rows"] = n_ohlc_bad
    if n_ohlc_bad:
        warnings.append(
            f"有 {n_ohlc_bad} 行 OHLC 不满足 high≥max(open,close) 且 low≤min(open,close)，"
            "可能是复权方式不一致或数据错位，因子计算易异常"
        )


def _check_dates(df: pd.DataFrame, errors: List[str], warnings: List[str], stats: Dict) -> None:
    """检查日期列可解析性与重复情况。"""
    if "date" not in df.columns:
        # SingleAssetData 允许用索引当日期；不阻断
        stats["date_col"] = False
        return
    stats["date_col"] = True
    dt = pd.to_datetime(df["date"], errors="coerce")
    n_bad = int(dt.isna().sum())
    stats["bad_dates"] = n_bad
    if n_bad:
        errors.append(f"日期列有 {n_bad} 个无法解析的值；请使用 YYYY-MM-DD 等标准日期格式")
        return
    stats["date_min"] = str(dt.min().date())
    stats["date_max"] = str(dt.max().date())
    n_dup = int(dt.duplicated().sum())
    stats["duplicate_dates"] = n_dup
    if n_dup:
        warnings.append(f"日期列有 {n_dup} 个重复值（同一天多条），单标的口径会全部保留，注意是否重复导入")


def validate_single(df: pd.DataFrame) -> Dict[str, Any]:
    """校验单标的口径（一条 OHLCV 时间序列，N=1）。"""
    errors: List[str] = []
    warnings: List[str] = []
    stats: Dict[str, Any] = {}

    norm = normalize_columns(df)
    missing = REQUIRED_OHLCV - set(norm.columns)
    if missing:
        errors.append(f"缺少必要列 {sorted(missing)}；需要 open/high/low/close/volume（大小写不敏感，支持 o/h/l/c/v 等别名）")
        return _pack(False, errors, warnings, stats)

    _check_numeric(norm, errors, warnings, stats)
    _check_ohlc_logic(norm, warnings, stats)
    _check_dates(norm, errors, warnings, stats)

    # 有效行 = OHLCV 全部可解析且有限的行（挖掘时 dropna 后真正剩下的）
    num = norm[list(REQUIRED_OHLCV)].apply(_numeric)
    valid_mask = num.notna().all(axis=1) & np.isfinite(num.to_numpy()).all(axis=1)
    n_valid = int(valid_mask.sum())
    stats["rows_total"] = int(len(norm))
    stats["rows_valid"] = n_valid
    stats["rows_dropped"] = int(len(norm) - n_valid)

    if n_valid <= DEFAULT_BACKTRACK + DEFAULT_FUTURE:
        errors.append(
            f"有效数据仅 {n_valid} 行，不足以挖掘：至少需 > {DEFAULT_BACKTRACK + DEFAULT_FUTURE} 行"
            f"（回看 {DEFAULT_BACKTRACK} + 预测 {DEFAULT_FUTURE}），否则表达式无法计算 IC"
        )
    elif n_valid < RECOMMENDED_ROWS:
        warnings.append(f"有效数据 {n_valid} 行偏少（建议 ≥ {RECOMMENDED_ROWS}），训练/样本外切分后可用样本会更少")

    # 全常数收盘价：没有任何收益信号，挖掘无意义
    close = _numeric(norm["close"])[valid_mask]
    if len(close) > 10 and float(close.std()) <= 1e-9 * max(1.0, abs(float(close.mean()))):
        errors.append("收盘价几乎恒定不变，没有收益波动，无法计算有意义的 IC")

    # long 面板当单标的用会把多个标的混成一条时间线，语义错误——明确提示改用 cross
    if "instrument" in norm.columns:
        n_sym = int(norm["instrument"].astype(str).nunique())
        if n_sym > 1:
            warnings.append(
                f"检测到 {n_sym} 个标的(instrument)；按单标的挖掘会把它们混成一条序列，"
                "如需横截面 IC 请在挖掘页选 cross 口径"
            )

    return _pack(not errors, errors, warnings, stats)


def validate_cross(df: pd.DataFrame) -> Dict[str, Any]:
    """校验横截面口径（long 面板：date + instrument + OHLCV，N>1）。"""
    errors: List[str] = []
    warnings: List[str] = []
    stats: Dict[str, Any] = {}

    norm = normalize_columns(df)
    need = REQUIRED_OHLCV | {"date", "instrument"}
    missing = need - set(norm.columns)
    if missing:
        errors.append(
            f"横截面需要 long 格式，缺少列 {sorted(missing)}；"
            "必需 date,instrument,open,high,low,close,volume"
        )
        return _pack(False, errors, warnings, stats)

    _check_numeric(norm, errors, warnings, stats)
    _check_ohlc_logic(norm, warnings, stats)

    dt = pd.to_datetime(norm["date"], errors="coerce")
    n_bad_date = int(dt.isna().sum())
    if n_bad_date:
        errors.append(f"日期列有 {n_bad_date} 个无法解析的值")
    instr = norm["instrument"].astype(str)
    n_instr = int(instr.nunique())
    stats["n_instruments"] = n_instr

    # 有效行
    num = norm[list(REQUIRED_OHLCV)].apply(_numeric)
    valid_mask = num.notna().all(axis=1) & np.isfinite(num.to_numpy()).all(axis=1) & dt.notna()
    vdt, vinstr = dt[valid_mask], instr[valid_mask]
    n_dates = int(vdt.nunique())
    stats["rows_total"] = int(len(norm))
    stats["rows_valid"] = int(valid_mask.sum())
    stats["n_dates"] = n_dates
    if n_dates:
        stats["date_min"] = str(vdt.min().date())
        stats["date_max"] = str(vdt.max().date())

    if n_instr < 2:
        errors.append(f"横截面至少需要 2 个标的（instrument），当前仅 {n_instr} 个")
    if n_dates <= DEFAULT_BACKTRACK + DEFAULT_FUTURE:
        errors.append(
            f"有效交易日仅 {n_dates} 个，不足以挖掘（需 > {DEFAULT_BACKTRACK + DEFAULT_FUTURE}）；"
            "横截面按日计算 IC，天数太少无法评价"
        )
    elif n_dates < RECOMMENDED_ROWS:
        warnings.append(f"有效交易日 {n_dates} 个偏少（建议 ≥ {RECOMMENDED_ROWS}）")

    # (date, instrument) 重复
    n_dup = int(vdt.astype(str).str.cat(vinstr, sep="|").duplicated().sum())
    stats["duplicate_pairs"] = n_dup
    if n_dup:
        warnings.append(f"有 {n_dup} 条重复的 (date,instrument) 记录，面板对齐时后者会覆盖前者，请去重")

    # 面板稀疏度：实际有效单元格 / (日期数 × 标的数)
    cells = n_dates * n_instr
    coverage = (int(valid_mask.sum()) / cells) if cells else 0.0
    stats["panel_coverage"] = round(coverage, 4)
    if 0 < coverage < 0.5:
        warnings.append(
            f"面板覆盖率仅 {coverage:.0%}（{int(valid_mask.sum())}/{cells}），"
            "大量 (日期,标的) 缺失，横截面 IC 会在很多天被跳过"
        )

    return _pack(not errors, errors, warnings, stats)


def _pack(usable: bool, errors: List[str], warnings: List[str], stats: Dict) -> Dict[str, Any]:
    return {"usable": usable, "errors": errors, "warnings": warnings, "stats": stats}


def validate_frame(df: pd.DataFrame) -> Dict[str, Any]:
    """
    对一份数据同时评估 single / cross 两种口径，产出统一报告。

    返回:
        {
          "ok": 是否至少一种口径可用,
          "usable_modes": ["single","cross"] 中可用的子集,
          "recommend": 推荐口径（优先 cross 若两者皆可用，否则可用的那个，否则 "none"）,
          "rows": 原始行数,
          "columns": 归一化后的列名,
          "single": validate_single 结果,
          "cross": validate_cross 结果,
          "summary": 人类可读的一句话结论,
        }
    """
    try:
        norm = normalize_columns(df)
        columns = [str(c) for c in norm.columns]
        rows_total = int(len(df))
    except Exception as ex:  # pragma: no cover - 防御性
        return {
            "ok": False, "usable_modes": [], "recommend": "none",
            "rows": 0, "columns": [], "error": f"读取列名失败: {ex}",
            "single": _pack(False, [str(ex)], [], {}),
            "cross": _pack(False, [str(ex)], [], {}),
            "summary": f"无法读取数据：{ex}",
        }

    single = validate_single(df)
    cross = validate_cross(df)
    usable = [m for m, r in (("single", single), ("cross", cross)) if r["usable"]]

    if "cross" in usable:
        recommend = "cross"
    elif "single" in usable:
        recommend = "single"
    else:
        recommend = "none"

    if not usable:
        reasons = single["errors"][:2] or cross["errors"][:2]
        summary = "两种口径均不可用：" + ("；".join(reasons) if reasons else "数据不符合挖掘要求")
    elif recommend == "cross" and "single" in usable:
        summary = "单标的与横截面均可用，推荐横截面（可用更多标的横向比较）"
    elif recommend == "cross":
        summary = "可作为横截面数据（long 面板）挖掘"
    else:
        summary = "可作为单标的时间序列数据挖掘；横截面需要 instrument 列与多标的"

    return {
        "ok": bool(usable),
        "usable_modes": usable,
        "recommend": recommend,
        "rows": rows_total,
        "columns": columns,
        "single": single,
        "cross": cross,
        "summary": summary,
    }
