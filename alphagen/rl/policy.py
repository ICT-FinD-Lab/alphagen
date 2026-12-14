import gymnasium as gym
import math
from typing import Any, Dict

import torch
import torch.nn.functional as F
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

from alphagen.data.expression import *


class PositionalEncoding(nn.Module):
    """正弦位置编码 —— PyTorch 官方 Transformer 教程的标准实现。

    出处：https://pytorch.org/tutorials/beginner/transformer_tutorial.html
    公式（Vaswani et al., 2017）：
        PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    数值与官方教程逐元素一致（test_policy_positional.py 守护）；用
    register_buffer 注册为不可训练常量，随模型保存/加载但不参与梯度。

    本实现按本项目的张量布局适配：pe 形状 [max_len, d_model]，forward 接受
    2D [seq_len, d_model] 或 3D [batch, seq_len, d_model]，沿序列维广播相加。
    """

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)                    # [max_len, 1]
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )                                                                # [ceil(d/2)]
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('_pe', pe)

    def forward(self, x: Tensor) -> Tensor:
        "x: ([batch_size, ]seq_len, embedding_dim)"
        seq_len = x.size(0) if x.dim() == 2 else x.size(1)
        return x + self._pe[:seq_len]  # type: ignore


class TransformerSharedNet(BaseFeaturesExtractor):
    def __init__(
        self,
        observation_space: gym.Space,
        n_encoder_layers: int,
        d_model: int,
        n_head: int,
        d_ffn: int,
        dropout: float,
        device: torch.device
    ):
        super().__init__(observation_space, d_model)

        assert isinstance(observation_space, gym.spaces.Box)
        n_actions = observation_space.high[0] + 1                   # type: ignore

        self._device = device
        self._d_model = d_model
        self._n_actions: float = n_actions

        self._token_emb = nn.Embedding(n_actions + 1, d_model, 0)   # Last one is [BEG]
        self._pos_enc = PositionalEncoding(d_model).to(device)

        self._transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_head,
                dim_feedforward=d_ffn, dropout=dropout,
                activation=lambda x: F.leaky_relu(x),               # type: ignore
                batch_first=True, device=device
            ),
            num_layers=n_encoder_layers,
            norm=nn.LayerNorm(d_model, eps=1e-5, device=device)
        )

    def forward(self, obs: Tensor) -> Tensor:
        bs, seqlen = obs.shape
        beg = torch.full((bs, 1), fill_value=self._n_actions, dtype=torch.long, device=obs.device)
        obs = torch.cat((beg, obs.long()), dim=1)
        pad_mask = obs == 0
        src = self._pos_enc(self._token_emb(obs))
        res = self._transformer(src, src_key_padding_mask=pad_mask)
        return res.mean(dim=1)


class LSTMSharedNet(BaseFeaturesExtractor):
    def __init__(
        self,
        observation_space: gym.Space,
        n_layers: int,
        d_model: int,
        dropout: float,
        device: torch.device
    ):
        super().__init__(observation_space, d_model)

        assert isinstance(observation_space, gym.spaces.Box)
        n_actions = observation_space.high[0] + 1                   # type: ignore

        self._device = device
        self._d_model = d_model
        self._n_actions: float = n_actions

        self._token_emb = nn.Embedding(n_actions + 1, d_model, 0)   # Last one is [BEG]
        self._pos_enc = PositionalEncoding(d_model).to(device)

        self._lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout
        )

    def forward(self, obs: Tensor) -> Tensor:
        bs, seqlen = obs.shape
        beg = torch.full((bs, 1), fill_value=self._n_actions, dtype=torch.long, device=obs.device)
        obs = torch.cat((beg, obs.long()), dim=1)
        real_len = (obs != 0).sum(1).max()
        src = self._pos_enc(self._token_emb(obs))
        res = self._lstm(src[:,:real_len])[0]
        return res.mean(dim=1)


class Decoder(BaseFeaturesExtractor):
    def __init__(
        self,
        observation_space: gym.Space,
        n_layers: int,
        d_model: int,
        n_head: int,
        d_ffn: int,
        dropout: float,
        device: torch.device
    ):
        super().__init__(observation_space, d_model)

        assert isinstance(observation_space, gym.spaces.Box)
        n_actions = observation_space.high[0] + 1                   # type: ignore

        self._device = device
        self._d_model = d_model
        self._n_actions: float = n_actions

        self._token_emb = nn.Embedding(n_actions + 1, d_model, 0)   # Last one is [BEG]
        self._pos_enc = PositionalEncoding(d_model).to(device)

        # Actually an encoder for now
        self._decoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_head, dim_feedforward=d_ffn,
                dropout=dropout, batch_first=True, device=device
            ),
            n_layers,
            norm=nn.LayerNorm(d_model, device=device)
        )

    def forward(self, obs: Tensor) -> Tensor:
        batch_size = obs.size(0)
        begins = torch.full(size=(batch_size, 1), fill_value=self._n_actions,
                            dtype=torch.long, device=obs.device)
        obs = torch.cat((begins, obs.type(torch.long)), dim=1)      # (bs, len)
        pad_mask = obs == 0
        res = self._token_emb(obs)                                  # (bs, len, d_model)
        res = self._pos_enc(res)                                    # (bs, len, d_model)
        res = self._decoder(res, src_key_padding_mask=pad_mask)     # (bs, len, d_model)
        return res.mean(dim=1)                                      # (bs, d_model)


# ---------------------------------------------------------------------------
# 策略网络“换脑子”工厂：按名称构建 MaskablePPO 的 policy_kwargs。
# 三个网络都定义在上面，这里只做统一选择和参数装配。
# ---------------------------------------------------------------------------
POLICY_NETWORKS = {
    "lstm": {
        "class": LSTMSharedNet,
        "desc": "LSTM 循环网络（原论文默认）：参数少、训练快，内置时序归纳偏置",
        "tunable": ["n_layers", "d_model", "dropout"],
    },
    "transformer": {
        "class": TransformerSharedNet,
        "desc": "Transformer 编码器：自注意力捕捉长程依赖，表达力更强但更吃数据",
        "tunable": ["n_layers", "d_model", "n_head", "d_ffn", "dropout"],
    },
    "decoder": {
        "class": Decoder,
        "desc": "Transformer 解码器式编码器（带 LayerNorm）：另一种注意力结构，可对比实验",
        "tunable": ["n_layers", "d_model", "n_head", "d_ffn", "dropout"],
    },
}


def build_features_extractor(
    policy: str = "lstm",
    device: "torch.device" = None,
    n_layers: int = 2,
    d_model: int = 128,
    n_head: int = 4,
    d_ffn: int = 256,
    dropout: float = 0.1,
) -> Dict[str, Any]:
    """返回一个可直接塞进 MaskablePPO(...) 的 policy_kwargs 字典。

    policy : "lstm" | "transformer" | "decoder"（大小写不敏感）
    """
    name = (policy or "lstm").lower()
    if name not in POLICY_NETWORKS:
        raise ValueError(
            f"未知策略网络 {policy!r}，可选: {list(POLICY_NETWORKS.keys())}"
        )
    if device is None:
        device = torch.device("cpu")

    common = dict(d_model=int(d_model), dropout=float(dropout), device=device)
    if name == "lstm":
        net_kwargs = dict(n_layers=int(n_layers), **common)
    elif name == "transformer":
        net_kwargs = dict(
            n_encoder_layers=int(n_layers), n_head=int(n_head), d_ffn=int(d_ffn), **common
        )
    else:  # decoder
        net_kwargs = dict(
            n_layers=int(n_layers), n_head=int(n_head), d_ffn=int(d_ffn), **common
        )

    # MultiheadAttention 要求 d_model 能被 n_head 整除
    if name in ("transformer", "decoder") and int(d_model) % max(1, int(n_head)) != 0:
        raise ValueError(
            f"d_model({d_model}) 必须能被 n_head({n_head}) 整除，否则多头注意力会报错"
        )

    return dict(
        features_extractor_class=POLICY_NETWORKS[name]["class"],
        features_extractor_kwargs=net_kwargs,
    )

