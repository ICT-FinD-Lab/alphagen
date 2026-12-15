"""
命令构建 / 参数透传测试（第二铁律：后端参数必须真实消费、脚本必须接受 flag）。

守护关系：
  catalog 每个方法参数 → _build_command 读取 → 目标脚本 argparse 接受。
防止出现"前端有旋钮、后端不读"或"后端构建 flag、脚本启动即崩"。
"""
from __future__ import annotations

import inspect
import re
import subprocess
import sys

import pytest

from web.api import main as M
from web.api.catalog import CATALOG

# 各方法命令实际归属的脚本模块
MODULE_MAP = {
    "single_asset_rl": "single_asset.train",
    "llm_only": "single_asset.all_methods",
    "gp": "single_asset.all_methods",
    "alpha158_lgbm": "single_asset.alpha158_lgbm",
    "naive": "single_asset.naive_baseline",
}

from conftest import full_params as _full_params


def _build_source() -> str:
    """命令构建相关函数源码合集，参数以字符串形式出现即视为被读取。"""
    src = inspect.getsource(M._build_command)
    for fn in (
        "_single_asset_args", "_policy_args", "_ppo_args",
        "_param_env", "_resolve_single_data", "_resolve_split",
    ):
        src += inspect.getsource(getattr(M, fn))
    return src


@pytest.mark.parametrize("method", [m["key"] for m in CATALOG["methods"]])
def test_every_method_builds_command(method):
    cmd = M._build_command(method, _full_params())
    assert isinstance(cmd, list) and len(cmd) >= 3
    assert cmd[0] == sys.executable
    assert cmd[1] == "-m"
    assert MODULE_MAP[method] in cmd


@pytest.mark.parametrize("method", [m["key"] for m in CATALOG["methods"]])
def test_every_param_consumed_by_build_command(method):
    params = [p["key"] for p in next(m for m in CATALOG["methods"] if m["key"] == method)["params"]]
    src = _build_source()
    missing = [k for k in params if f'"{k}"' not in src and f"'{k}'" not in src]
    # llm_api_key 走环境变量注入，不进命令行，属于合法例外
    missing = [k for k in missing if k != "llm_api_key"]
    assert missing == [], f"{method} 有参数未被命令构建读取: {missing}"


@pytest.mark.parametrize("method", [m["key"] for m in CATALOG["methods"]])
def test_generated_flags_accepted_by_script(method):
    cmd = M._build_command(method, _full_params())
    flags = {t for t in cmd if t.startswith("--")}
    mod = MODULE_MAP[method]
    r = subprocess.run(
        [sys.executable, "-m", mod, "--help"],
        capture_output=True, text=True, cwd=str(M.REPO_ROOT),
    )
    supported = set(re.findall(r"--[a-z_][a-z0-9_]*", r.stdout + r.stderr))
    unknown = sorted(flags - supported)
    assert unknown == [], f"{method} 生成的 flag 脚本不认识: {unknown}"


def test_unknown_method_rejected():
    from fastapi import HTTPException

    with pytest.raises(HTTPException):
        M._build_command("not_a_method", {})


def test_rank_ic_flag_is_conditional():
    params = _full_params()
    params["rank_ic"] = True
    assert "--rank_ic" in M._build_command("single_asset_rl", params)
    params["rank_ic"] = False
    assert "--rank_ic" not in M._build_command("single_asset_rl", params)


def test_all_methods_dual_mode():
    """守护：5 种方法都支持 --mode single|cross 双口径。"""
    for method in MODULE_MAP:
        params = _full_params()
        params.update(mode="single")
        single = M._build_command(method, params)
        params.update(mode="cross")
        cross = M._build_command(method, params)
        assert "--mode" in single and "single" in single
        assert "--mode" in cross and "cross" in cross


def test_gp_official_flags():
    """守护：官方 gplearn GP 的关键参数真实透传。"""
    params = _full_params()
    cmd = M._build_command("gp", params)
    for flag in ("--population_size", "--tournament_size", "--feature_windows",
                 "--p_crossover", "--parsimony_coefficient"):
        assert flag in cmd, f"GP 缺少官方引擎参数 {flag}"
    # 移除的自研参数不应再出现
    assert "--mutual_ic_thres" not in cmd


def test_removed_methods_rejected():
    """守护：DSO / HARLA / 独立 Alpha158 已移除。"""
    from fastapi import HTTPException
    for dead in ("dso", "rl_harla", "alpha158"):
        with pytest.raises(HTTPException):
            M._build_command(dead, {})
