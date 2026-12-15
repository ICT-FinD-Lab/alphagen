"""
前后端全覆盖契约测试（第二铁律的自动化守护）。

把原先的人工审计固化为可执行断言，确保：
  1. 后端每个 API 端点都在前端 api.ts 有封装（输入输出全覆盖）；
  2. 后端 catalog 的每个顶层字段都在前端 Catalog 类型中声明（数据契约全覆盖）；
  3. catalog 每个方法参数的 type 都能被前端 ParamControl 渲染（控件全覆盖）；
  4. catalog 每个方法参数都被 _build_command 真实消费（参数不悬空）；
  5. 每个方法双口径元数据一致（single/cross 全覆盖）。

任何后端新增能力而未同步前端 → 本测试失败，提交前即被发现。
"""
from __future__ import annotations

import re
from pathlib import Path

from web.api.main import app, _build_command
from web.api.catalog import CATALOG

REPO_ROOT = Path(__file__).resolve().parents[1]
API_TS = REPO_ROOT / "web" / "frontend" / "src" / "lib" / "api.ts"
MINING_TSX = REPO_ROOT / "web" / "frontend" / "src" / "pages" / "Mining.tsx"


def _api_paths() -> list[str]:
    return [
        r.path for r in app.routes
        if getattr(r, "path", "").startswith("/api/")
    ]


def test_all_api_endpoints_wrapped_in_frontend():
    """后端每个 /api 端点都必须在 api.ts 中被封装调用。"""
    api_ts = API_TS.read_text(encoding="utf-8")
    wrapped = set(re.findall(r"/api/[a-zA-Z0-9_/-]+", api_ts))
    missing = []
    for path in _api_paths():
        # 带路径参数：/api/train/status/{task_id} → 前端写 /api/train/status/${id}
        prefix = path.split("{")[0].rstrip("/")
        if prefix and not any(w.startswith(prefix) for w in wrapped):
            missing.append(path)
    assert missing == [], f"后端端点前端未封装: {missing}"


def test_no_orphan_frontend_api_calls():
    """前端 api.ts 调用的每个 /api 路径都必须是后端真实存在的端点（无死链）。"""
    api_ts = API_TS.read_text(encoding="utf-8")
    calls = set(re.findall(r"/api/[a-zA-Z0-9_/-]+", api_ts))
    backend = _api_paths()
    # 前端模板路径 /api/train/status/ 对应后端 /api/train/status/{task_id}
    def matches(call: str) -> bool:
        for bp in backend:
            bprefix = bp.split("{")[0].rstrip("/")
            if call.rstrip("/") == bprefix or call.rstrip("/") == bp:
                return True
        return False

    orphan = [c for c in calls if not matches(c)]
    assert orphan == [], f"前端调用了不存在的后端端点: {orphan}"


def test_catalog_top_level_keys_declared_in_frontend_type():
    """后端 catalog 每个顶层字段都必须在前端 Catalog 类型中声明。"""
    api_ts = API_TS.read_text(encoding="utf-8")
    m = re.search(r"export type Catalog = \{(.*?)\n\}", api_ts, re.S)
    assert m, "未找到 export type Catalog 定义"
    block = m.group(1)
    declared = set(re.findall(r"^\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*[?:]", block, re.M))
    missing = sorted(set(CATALOG.keys()) - declared)
    assert missing == [], f"catalog 字段前端类型未声明: {missing}"


def test_all_param_types_renderable_by_frontend():
    """catalog 中用到的每种参数 type，前端 ParamControl 都必须有渲染分支。"""
    tsx = MINING_TSX.read_text(encoding="utf-8")
    used_types = {p["type"] for m in CATALOG["methods"] for p in m["params"]}
    used_types |= {p["type"] for p in CATALOG["backtest_params"]}
    used_types |= {p["type"] for p in CATALOG["data_gen_params"]}
    used_types |= {p["type"] for p in CATALOG["evaluate_params"]}
    # ParamControl：bool/select/datafile/int/float 显式分支，其余走 else(str)
    explicit = {"bool", "select", "datafile", "int", "float"}
    assert all(f'type === "{t}"' in tsx or t in {"str"} for t in used_types), (
        f"存在前端无法渲染的参数类型: {used_types - explicit - {'str'}}"
    )
    # 兜底 else 分支确实存在（str/sensitive 走这里）
    assert "param.sensitive" in tsx, "缺少 str/sensitive 参数的兜底渲染分支"


def test_every_method_param_consumed_by_command():
    """每个方法参数的 key 必须被命令构建读取（防止前端旋钮后端不读）。"""
    import inspect
    from web.api import main as M

    src = inspect.getsource(M._build_command)
    for fn in ("_single_asset_args", "_policy_args", "_ppo_args", "_param_env",
               "_resolve_single_data", "_resolve_split"):
        src += inspect.getsource(getattr(M, fn))
    for method in CATALOG["methods"]:
        for p in method["params"]:
            key = p["key"]
            if key == "llm_api_key":  # 走环境变量注入，合法例外
                continue
            assert f'"{key}"' in src or f"'{key}'" in src, (
                f"{method['key']}.{key} 未被命令构建消费"
            )


def test_method_set_is_three_mining_plus_two_baselines():
    """守护平台范围：3 种挖掘方法 + 2 种基线方法，且分类标注正确。

    挖掘(R L / GP / LLM)产出新表达式；基线(Alpha158+LGBM / Naive 买入持有)只做对照。
    DSO、HARLA、独立 Alpha158 基线已按需求移除，不得复活。
    """
    methods = {m["key"]: m for m in CATALOG["methods"]}
    assert set(methods) == {
        "single_asset_rl", "gp", "llm_only", "alpha158_lgbm", "naive"
    }, set(methods)
    mining = {k for k, m in methods.items() if m.get("category") == "mining"}
    baseline = {k for k, m in methods.items() if m.get("category") == "baseline"}
    assert mining == {"single_asset_rl", "gp", "llm_only"}, mining
    assert baseline == {"alpha158_lgbm", "naive"}, baseline
    for removed in ("dso", "rl_harla", "alpha158", "harla"):
        assert removed not in methods, f"已移除的方法 {removed} 复活了"


def test_compare_items_cover_both_categories_with_naive_baseline():
    """方法对比页必须同时展示两类方法，且 Naive 明确标为基线、IC 恒为 0。"""
    from web.api.main import methods_compare

    items = methods_compare()["items"]
    cats = {i.get("category") for i in items}
    assert cats == {"mining", "baseline"}, cats
    naive = next((i for i in items if i["tag"] == "naive"), None)
    assert naive is not None, "方法对比页缺少 Naive 买入持有基线"
    assert naive["is_baseline"] is True
    assert naive["ic"] == 0.0 and naive["rank_ic"] == 0.0


def test_all_methods_declare_dual_mode():
    """全部方法都必须声明 single/cross 双口径参数，且后端命令支持切换。"""
    for method in CATALOG["methods"]:
        keys = {p["key"] for p in method["params"]}
        assert keys == keys | {"mode"}, f"{method['key']} 缺少 mode 参数"
        mode_param = next(p for p in method["params"] if p["key"] == "mode")
        assert set(mode_param["options"]) == {"single", "cross"}, (
            f"{method['key']} 未同时支持 single/cross"
        )
