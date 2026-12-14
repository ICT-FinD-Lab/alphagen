"""RL 动作掩码缓存契约测试。

守护：SB3 每步调用两次 action_masks，缓存必须消除重复计算且不能返回过期掩码。
"""
import numpy as np
import torch

from single_asset.engine import SharedContext
from alphagen.rl.env.wrapper import AlphaEnv, SIZE_OP
from alphagen.data.tokens import FeatureToken
from alphagen.data.feature_type import FeatureType


def _make_env():
    ctx = SharedContext("web/api/demo/demo_ohlcv.csv", pool_capacity=6,
                        device="cpu", seed=0)
    return AlphaEnv(pool=ctx.pool, device=torch.device("cpu"), print_expr=False)


def test_same_state_returns_cached_mask():
    """同一 builder 状态下重复调用必须返回完全一致的动作掩码。"""
    env = _make_env()
    env.reset()
    m0 = env.action_masks().copy()
    m1 = env.action_masks()
    assert np.array_equal(m0, m1)


def test_mask_recomputed_after_token_added():
    """加入 token 改变 builder 状态后，缓存失效并产出新掩码。"""
    env = _make_env()
    env.reset()
    before = env.action_masks().copy()
    close_action = SIZE_OP + int(FeatureType.CLOSE)
    env.step(close_action)
    after = env.action_masks()
    assert not np.array_equal(before, after), "状态变化后掩码应改变"


def test_builder_validated_only_once_per_state():
    """连续三次 action_masks 调用，builder 校验只执行一次（缓存生效）。"""
    env = _make_env()
    env.reset()
    core = env.env
    core._cached_valid = None
    calls = [0]
    orig = core._builder.validate_dt

    def spy():
        calls[0] += 1
        return orig()

    core._builder.validate_dt = spy
    env.action_masks()
    env.action_masks()
    env.action_masks()
    assert calls[0] == 1


def test_mask_recomputed_after_reset():
    """reset 后缓存失效，掩码基于全新 builder 状态。"""
    env = _make_env()
    env.reset()
    close_action = SIZE_OP + int(FeatureType.CLOSE)
    env.step(close_action)
    env.reset()
    # reset 后应与全新环境一致
    fresh = _make_env()
    fresh.reset()
    assert np.array_equal(env.action_masks(), fresh.action_masks())
