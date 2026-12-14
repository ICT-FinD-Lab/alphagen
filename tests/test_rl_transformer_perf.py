"""Transformer 策略网络专项性能优化的正确性 / 等价性守护。

优化两项（针对 Transformer 特有瓶颈，区别于此前针对 LSTM 的优化）：
  1. padding 裁剪：只把 batch 内真实最长序列喂给自注意力，去掉尾部纯 padding
     的 O(seq²) 计算。已证明裁剪不改变任何有效 token 的 encoder 输出。
  2. masked 池化：只对非 padding 位置求平均，修复旧 `mean(dim=1)` 把 padding
     位置的非零表示算入、稀释真实信号的问题；"mean" 模式保留旧行为供 A/B。

本测试确保：性能优化不牺牲数值正确性（铁律），且全链路参数被工厂正确装配。
"""
import gymnasium as gym
import numpy as np
import pytest
import torch

from alphagen.config import MAX_EXPR_LENGTH
from alphagen.rl.policy import (
    Decoder,
    TransformerSharedNet,
    _pool_valid,
    build_features_extractor,
)

DEV = torch.device("cpu")
N_ACTIONS = 60


def _space():
    return gym.spaces.Box(low=0, high=N_ACTIONS - 1,
                          shape=(MAX_EXPR_LENGTH,), dtype=np.uint8)


def _make_net(cls, pool_mode="masked", d_model=64):
    kw = dict(observation_space=_space(), d_model=d_model, n_head=4,
              d_ffn=128, dropout=0.0, device=DEV, pool_mode=pool_mode)
    if cls is TransformerSharedNet:
        kw["n_encoder_layers"] = 2
    else:
        kw["n_layers"] = 2
    net = cls(**kw)
    net._n_actions = float(N_ACTIONS)
    net.eval()
    return net


def _make_obs(batch, expr_len):
    """前 expr_len 个 token 为有效动作(1..n)，其余 0 padding。"""
    obs = torch.zeros(batch, MAX_EXPR_LENGTH, dtype=torch.long)
    for i in range(batch):
        ln = min(expr_len, MAX_EXPR_LENGTH)
        obs[i, :ln] = torch.randint(1, N_ACTIONS, (ln,))
    return obs


def _make_obs_varied(lengths):
    """batch 内样本长度不一，裁剪到 max 后短样本尾部仍有 padding。"""
    obs = torch.zeros(len(lengths), MAX_EXPR_LENGTH, dtype=torch.long)
    for i, ln in enumerate(lengths):
        obs[i, :min(ln, MAX_EXPR_LENGTH)] = torch.randint(1, N_ACTIONS, (min(ln, MAX_EXPR_LENGTH),))
    return obs


def _append_beg(obs, n_actions):
    bs = obs.shape[0]
    beg = torch.full((bs, 1), fill_value=n_actions, dtype=torch.long)
    return torch.cat((beg, obs.long()), dim=1)


@pytest.mark.parametrize("cls", [TransformerSharedNet, Decoder])
def test_trim_padding_preserves_valid_positions(cls):
    """裁剪尾部纯 padding 后，有效位置的 encoder 输出逐元素不变（<1e-5）。"""
    torch.manual_seed(0)
    net = _make_net(cls)
    bs, expr_len = 6, 4
    obs = _make_obs(bs, expr_len)
    full = _append_beg(obs, net._n_actions)
    real_len = int((full != 0).sum(1).max())

    with torch.no_grad():
        pm_full = full == 0
        src_full = net._pos_enc(net._token_emb(full))
        enc = net._transformer if cls is TransformerSharedNet else net._decoder
        out_full = enc(src_full, src_key_padding_mask=pm_full)

        trimmed = full[:, :real_len]
        pm_trim = trimmed == 0
        src_trim = net._pos_enc(net._token_emb(trimmed))
        out_trim = enc(src_trim, src_key_padding_mask=pm_trim)

        assert real_len < full.shape[1]  # 确实裁剪了
        diff = (out_full[:, :real_len] - out_trim).abs().max().item()
        assert diff < 1e-5, f"裁剪改变了有效位置输出: {diff}"


@pytest.mark.parametrize("cls", [TransformerSharedNet, Decoder])
def test_masked_pooling_ignores_padding(cls):
    """masked 池化结果对 padding 位置的取值完全不敏感。"""
    torch.manual_seed(1)
    net = _make_net(cls, pool_mode="masked")
    bs, seq, d = 4, 8, 64
    res = torch.randn(bs, seq, d)
    pm = torch.zeros(bs, seq, dtype=torch.bool)
    pm[:, 4:] = True  # 后半段是 padding

    a = _pool_valid(res, pm, "masked")
    res2 = res.clone()
    res2[:, 4:] = 12345.0  # 任意改动 padding 位置的表示
    b = _pool_valid(res2, pm, "masked")
    assert torch.allclose(a, b, atol=1e-6)


def test_masked_mean_differs_from_old_mean():
    """确认旧 mean 确实被 padding 稀释（两种模式产生不同输出，A/B 有意义）。"""
    torch.manual_seed(2)
    res = torch.randn(3, 10, 16)
    pm = torch.zeros(3, 10, dtype=torch.bool)
    pm[:, 6:] = True
    a = _pool_valid(res, pm, "masked")
    b = _pool_valid(res, pm, "mean")
    assert not torch.allclose(a, b, atol=1e-3)


@pytest.mark.parametrize("cls", [TransformerSharedNet, Decoder])
def test_forward_masks_pool_mode(cls):
    """pool_mode 真正影响 forward 输出，且两种模式都有限、形状正确。"""
    torch.manual_seed(3)
    net_m = _make_net(cls, pool_mode="masked")
    net_a = _make_net(cls, pool_mode="mean")
    net_a.load_state_dict(net_m.state_dict())  # 同权重，只有池化模式不同
    # 变长 batch：裁剪到 max=5 后，短样本尾部有 padding → 两种模式应不同
    obs = _make_obs_varied([1, 2, 3, 4, 5])
    with torch.no_grad():
        om = net_m(obs)
        oa = net_a(obs)
    assert om.shape == (5, 64)
    assert torch.isfinite(om).all() and torch.isfinite(oa).all()
    assert not torch.allclose(om, oa, atol=1e-3)


@pytest.mark.parametrize("cls", [TransformerSharedNet, Decoder])
def test_forward_handles_all_padding_and_full_seq(cls):
    """边界：全 padding(仅 BEG) 与满长度序列都能稳定前向。"""
    net = _make_net(cls)
    # 全 padding：obs 全 0 → 加 BEG 后长度 1
    zero = torch.zeros(2, MAX_EXPR_LENGTH, dtype=torch.long)
    # 满长度
    full = _make_obs(2, MAX_EXPR_LENGTH)
    with torch.no_grad():
        for o in (zero, full):
            out = net(o)
            assert out.shape == (2, 64)
            assert torch.isfinite(out).all()


def test_factory_passes_pool_mode_to_attention_nets():
    """工厂把 pool_mode 正确装配进 transformer/decoder，且 lstm 不受影响。"""
    for name in ("transformer", "decoder"):
        kw = build_features_extractor(policy=name, device=DEV,
                                      d_model=64, n_head=4, pool_mode="mean")
        assert kw["features_extractor_kwargs"]["pool_mode"] == "mean"
        kw2 = build_features_extractor(policy=name, device=DEV,
                                       d_model=64, n_head=4, pool_mode="masked")
        assert kw2["features_extractor_kwargs"]["pool_mode"] == "masked"
    # LSTM 不吃 pool_mode
    kw3 = build_features_extractor(policy="lstm", device=DEV, d_model=64)
    assert "pool_mode" not in kw3["features_extractor_kwargs"]


def test_factory_normalizes_pool_mode_alias():
    """非法/别名 pool_mode 归一到 masked，避免透传非法字符串到构造器。"""
    kw = build_features_extractor(policy="transformer", device=DEV,
                                  d_model=64, n_head=4, pool_mode="MEAN")
    assert kw["features_extractor_kwargs"]["pool_mode"] == "mean"
    kw = build_features_extractor(policy="transformer", device=DEV,
                                  d_model=64, n_head=4, pool_mode="weird")
    assert kw["features_extractor_kwargs"]["pool_mode"] == "masked"
