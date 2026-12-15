"""
运行时全局配置持久化层。

前端 Settings 页保存的全局配置写入 runtime_config.json，随后：
  1) 主进程启动时 apply_to_env() 把配置注入 os.environ；
  2) 训练子进程启动时 _param_env() 再次注入（保证子进程拿到最新值）；
  3) alphagen/config.py 从这些环境变量读取常量，从而"前端设置真正生效"。

这样原来写死在 config.py 的 MAX_EXPR_LENGTH / DELTA_TIMES / CONSTANTS /
REWARD_PER_STEP / OPERATORS 等变量就都可以在前端设置。
"""
import json
import os
from pathlib import Path
from typing import Any, Dict

STORE_PATH = Path(__file__).resolve().parent / "runtime_config.json"

# 每个全局配置项：type / 默认值 / 环境变量名 / 前端展示元信息
SCHEMA: Dict[str, Dict[str, Any]] = {
    "MAX_EXPR_LENGTH": {
        "type": "int", "default": 15, "min": 5, "max": 40, "step": 1,
        "env": "AG_MAX_EXPR_LENGTH", "desc": "表达式最大长度（动作序列上限）。重启训练生效。",
    },
    "MAX_EPISODE_LENGTH": {
        "type": "int", "default": 256, "min": 64, "max": 512, "step": 32,
        "env": "AG_MAX_EPISODE_LENGTH", "desc": "单局最大动作数。重启训练生效。",
    },
    "DELTA_TIMES": {
        "type": "int_list", "default": [1, 5, 10, 20, 40],
        "env": "AG_DELTA_TIMES", "desc": "可选时间窗集合（直接影响动作空间维度，重启训练生效）。",
    },
    "CONSTANTS": {
        "type": "float_list", "default": [-30.0, -10.0, -5.0, -2.0, -1.0, -0.5, 0.0, 1e-12, 0.01, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0],
        "env": "AG_CONSTANTS", "desc": "表达式可选常数集合（逗号分隔，重启训练生效）。",
    },
    "REWARD_PER_STEP": {
        "type": "float", "default": 0.0, "min": -1.0, "max": 1.0, "step": 0.01,
        "env": "AG_REWARD_PER_STEP", "desc": "每步基础奖励（Guass 误差之外的固定奖励）。",
    },
    "OPERATORS": {
        "type": "str_list",
        # 全集 44 个算子全部默认启用：原 36 个
        # + Alpha158 缺口 8 个(Slope/Rsquare/Resi/Quantile20/Quantile80/TSRank/IdxMax/IdxMin)。
        # 顺序与 config._DEFAULT_OPERATORS / expression.Operators 一致。
        "default": ["Abs", "Sign", "Log", "Sqrt", "Inverse", "Sin", "Cos", "CSRank",
                    "Add", "Sub", "Mul", "Div", "Pow", "Mod", "Greater", "Less",
                    "Ref", "Mean", "Sum", "Std", "Var", "Skew", "Kurt", "Max", "Min",
                    "Med", "Mad", "Rank", "ArgMax", "ArgMin", "Delta", "WMA", "EMA",
                    "Cov", "Corr", "Beta",
                    "Slope", "Rsquare", "Resi", "Quantile20", "Quantile80",
                    "TSRank", "IdxMax", "IdxMin"],
        "env": "AG_OPERATORS", "desc": "启用算子集合（影响动作空间，重启训练生效）。全集44个默认全开（含 Alpha158 缺口算子）。",
    },
}


def load_config() -> Dict[str, Any]:
    data = {k: v["default"] for k, v in SCHEMA.items()}
    if STORE_PATH.exists():
        try:
            user = json.loads(STORE_PATH.read_text(encoding="utf-8"))
            for k, v in user.items():
                if k in data:
                    data[k] = v
        except Exception:
            pass
    return data


def save_config(data: Dict[str, Any]) -> Dict[str, Any]:
    clean = {k: data[k] for k in SCHEMA if k in data}
    STORE_PATH.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
    return load_config()


def reset_config() -> Dict[str, Any]:
    if STORE_PATH.exists():
        STORE_PATH.unlink()
    return load_config()


def config_to_env(cfg: Dict[str, Any] | None = None) -> Dict[str, str]:
    cfg = cfg or load_config()
    env: Dict[str, str] = {}
    for k, spec in SCHEMA.items():
        v = cfg.get(k, spec["default"])
        t = spec["type"]
        if t in ("int_list", "float_list", "str_list"):
            env[spec["env"]] = ",".join(str(x) for x in v)
        else:
            env[spec["env"]] = str(v)
    return env


def apply_to_env() -> None:
    for k, v in config_to_env().items():
        os.environ[k] = v


def schema_for_catalog() -> Dict[str, Any]:
    cfg = load_config()
    out: Dict[str, Any] = {}
    for k, spec in SCHEMA.items():
        item = {kk: vv for kk, vv in spec.items() if kk != "env"}
        item["value"] = cfg.get(k, spec["default"])
        item["editable"] = True
        out[k] = item
    return out
