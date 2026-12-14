"""
位置编码与策略网络工厂单测。

守护两点：
  1. PositionalEncoding 数值与 PyTorch 官方 Transformer 教程公式逐元素一致，
     且为不可训练 buffer。
  2. build_features_extractor 工厂对三种官方底座网络（LSTM/Transformer/Decoder）
     产出正确的 policy_kwargs，并拦截非法参数（这是"换脑子"功能的契约）。
"""
import math

import pytest
import torch

from alphagen.rl.policy import (
    POLICY_NETWORKS,
    Decoder,
    LSTMSharedNet,
    PositionalEncoding,
    TransformerSharedNet,
    build_features_extractor,
)


def test_positional_encoding_matches_official_formula():
    d_model, max_len = 16, 32
    pe = PositionalEncoding(d_model, max_len)
    pos = torch.arange(max_len).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
    expected = torch.zeros(max_len, d_model)
    expected[:, 0::2] = torch.sin(pos * div)
    expected[:, 1::2] = torch.cos(pos * div)
    assert torch.allclose(pe._pe, expected, atol=1e-6)


def test_positional_encoding_is_registered_buffer():
    pe = PositionalEncoding(8)
    assert "_pe" in dict(pe.named_buffers())
    assert "_pe" not in dict(pe.named_parameters())


def test_positional_encoding_forward_2d_and_3d():
    pe = PositionalEncoding(8)
    x2 = torch.zeros(5, 8)
    assert pe(x2).shape == (5, 8)
    x3 = torch.zeros(4, 5, 8)
    assert pe(x3).shape == (4, 5, 8)


def test_features_extractor_factory_three_networks():
    for name, cls in [
        ("lstm", LSTMSharedNet),
        ("transformer", TransformerSharedNet),
        ("decoder", Decoder),
    ]:
        kwargs = build_features_extractor(policy=name, device=torch.device("cpu"), d_model=8, n_head=2)
        assert kwargs["features_extractor_class"] is cls
        assert "features_extractor_kwargs" in kwargs


def test_features_extractor_factory_rejects_bad_inputs():
    with pytest.raises(ValueError):
        build_features_extractor(policy="unknown")
    # d_model 必须能被 n_head 整除（多头注意力约束）
    with pytest.raises(ValueError):
        build_features_extractor(policy="transformer", d_model=10, n_head=3)


def test_policy_networks_registry_complete():
    assert set(POLICY_NETWORKS) == {"lstm", "transformer", "decoder"}
