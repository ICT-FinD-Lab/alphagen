"""算子扩展守护测试（启用 6 算子 + 新增 8 算子）。

覆盖三条铁律：
  1. 数值正确性：每个新算子的 _apply 与 numpy 参照逐元素一致（含近零/负数边界）；
  2. 解析链路：新算子能被 ExpressionParser 解析成对应类（Web 表达式/回测共用）；
  3. 前后端全覆盖：catalog 声明、config 默认启用、expression.Operators 全集三者一致。
"""
import numpy as np
import pytest
import torch

from alphagen.data import expression as E
from alphagen.data.parser import ExpressionParser
from alphagen.config import OPERATORS as CONFIG_OPERATORS, _OPERATOR_BY_NAME
from web.api.catalog import OPERATORS as CATALOG_OPERATORS


# 本轮"启用"的 6 个已实现算子
ENABLED_SIX = ["Sign", "CSRank", "Pow", "Skew", "Kurt", "Rank"]
# 本轮"新增"的 8 个算子
NEW_EIGHT = ["Sqrt", "Inverse", "Sin", "Cos", "Mod", "ArgMax", "ArgMin", "Beta"]


# ---------------------------------------------------------------------------
# 1. 数值正确性
# ---------------------------------------------------------------------------
def test_sqrt_matches_abs_sqrt():
    """Sqrt 对绝对值开方，负数不产生 NaN。"""
    x = torch.tensor([4.0, -9.0, 0.0, 2.25])
    out = E.Sqrt(x)._apply(x)
    np.testing.assert_allclose(out.numpy(), np.sqrt(np.abs(x.numpy())))


def test_inverse_matches_reciprocal_with_zero_guard():
    """Inverse 近零置 0，其余等于 1/x。"""
    x = torch.tensor([2.0, -4.0, 0.0, 1e-9])
    out = E.Inverse(x)._apply(x)
    arr = x.numpy()
    expect = np.where(np.abs(arr) < 1e-6, 0.0, 1.0 / np.where(np.abs(arr) < 1e-6, 1.0, arr))
    np.testing.assert_allclose(out.numpy(), expect)
    assert torch.isfinite(out).all()


def test_sin_cos_match_numpy():
    x = torch.tensor([0.0, np.pi / 2, np.pi, -np.pi / 4], dtype=torch.float32)
    np.testing.assert_allclose(E.Sin(x)._apply(x).numpy(), np.sin(x.numpy()), atol=1e-6)
    np.testing.assert_allclose(E.Cos(x)._apply(x).numpy(), np.cos(x.numpy()), atol=1e-6)


def test_mod_matches_fmod_with_zero_guard():
    a = torch.tensor([7.0, -7.0, 5.5, 3.0])
    b = torch.tensor([3.0, 3.0, 2.0, 0.0])
    out = E.Mod(a, b)._apply(a, b)
    expect = np.where(np.abs(b.numpy()) < 1e-6, 0.0,
                      np.fmod(a.numpy(), np.where(np.abs(b.numpy()) < 1e-6, 1.0, b.numpy())))
    np.testing.assert_allclose(out.numpy(), expect)
    assert torch.isfinite(out).all()


def test_argmax_argmin_positions():
    """ArgMax/ArgMin 返回窗口内极值相对位置。"""
    # 形状 (L=1, S=1, W=5)
    w = torch.tensor([[[3.0, 1.0, 5.0, 2.0, 4.0]]])
    assert E.ArgMax(torch.zeros(1), 5)._apply(w).item() == 2
    assert E.ArgMin(torch.zeros(1), 5)._apply(w).item() == 1


def test_beta_matches_cov_over_var():
    rng = np.random.default_rng(7)
    lhs = torch.tensor(rng.normal(size=(2, 3, 20)).astype(np.float32))
    rhs = torch.tensor(rng.normal(size=(2, 3, 20)).astype(np.float32))
    out = E.Beta(0.0, 0.0, 20)._apply(lhs, rhs)
    cl = lhs.numpy() - lhs.numpy().mean(axis=-1, keepdims=True)
    cr = rhs.numpy() - rhs.numpy().mean(axis=-1, keepdims=True)
    cov = (cl * cr).sum(axis=-1)
    var = (cr ** 2).sum(axis=-1)
    expect = np.where(var < 1e-6, 0.0, cov / np.where(var < 1e-6, 1.0, var))
    np.testing.assert_allclose(out.numpy(), expect, atol=1e-5)


def test_beta_constant_rhs_is_zero():
    """rhs 恒定(方差=0)时 Beta 置 0，不产生 NaN。"""
    lhs = torch.tensor([[[1.0, 2.0, 3.0]]])
    rhs = torch.ones(1, 1, 3)
    out = E.Beta(0.0, 0.0, 3)._apply(lhs, rhs)
    assert torch.isfinite(out).all() and (out == 0).all()


# ---------------------------------------------------------------------------
# 2. 解析链路（Web 表达式实验室 / 回测共用同一 parser）
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("expr,cls", [
    ("Sqrt($close)", E.Sqrt),
    ("Inverse($volume)", E.Inverse),
    ("Sin($close)", E.Sin),
    ("Cos($high)", E.Cos),
    ("Mod($close,3)", E.Mod),
    ("ArgMax($close,20)", E.ArgMax),
    ("ArgMin($low,10)", E.ArgMin),
    ("Beta($close,$volume,20)", E.Beta),
    ("Sign($close)", E.Sign),
    ("Pow($close,2)", E.Pow),
    ("Skew($close,20)", E.Skew),
    ("Kurt($close,20)", E.Kurt),
    ("Rank($close,20)", E.Rank),
    ("CSRank($close)", E.CSRank),
])
def test_new_and_enabled_operators_parse(expr, cls):
    parser = ExpressionParser(E.Operators, ignore_case=True,
                              non_positive_time_deltas_allowed=True)
    node = parser.parse(expr)
    assert isinstance(node, cls), f"{expr} 应解析为 {cls.__name__}, 得到 {type(node).__name__}"


# ---------------------------------------------------------------------------
# 3. 前后端全覆盖一致
# ---------------------------------------------------------------------------
def test_all_operators_three_way_consistent():
    """expression.Operators / config.OPERATORS / catalog 三处算子名集合一致。"""
    expr_names = {c.__name__ for c in E.Operators}
    cfg_names = {c.__name__ for c in CONFIG_OPERATORS}
    cat_names = {o["name"] for o in CATALOG_OPERATORS}
    assert expr_names == cfg_names == cat_names, (
        f"算子三处不一致: expression={expr_names ^ cfg_names}, catalog={expr_names ^ cat_names}"
    )
    assert _OPERATOR_BY_NAME.keys() == expr_names


def test_six_previously_disabled_now_enabled():
    """原先禁用的 6 个算子和 8 个新算子在 catalog 中均已启用。"""
    by_name = {o["name"]: o for o in CATALOG_OPERATORS}
    for name in ENABLED_SIX + NEW_EIGHT:
        assert name in by_name, f"catalog 缺少算子 {name}"
        assert by_name[name]["enabled"] is True, f"算子 {name} 仍未启用"


def test_new_operator_arity_and_kind():
    by_name = {o["name"]: o for o in CATALOG_OPERATORS}
    expect = {
        "Sqrt": (1, "unary"), "Inverse": (1, "unary"),
        "Sin": (1, "unary"), "Cos": (1, "unary"),
        "Mod": (2, "binary"), "ArgMax": (1, "rolling"),
        "ArgMin": (1, "rolling"), "Beta": (2, "pair_rolling"),
    }
    for name, (arity, kind) in expect.items():
        assert by_name[name]["arity"] == arity
        assert by_name[name]["kind"] == kind
