"""EvalCallback.save_freq 契约测试。

守护：完整 PPO 模型按频率保存以减少长训练 I/O；轻量因子池 JSON 始终保存。
"""
import json
import os
import tempfile

from single_asset.train import EvalCallback


class _FakePool:
    size = 3
    best_ic_ret = 0.1

    def test_ensemble(self, c):
        return 0.1, 0.2

    def to_json_dict(self):
        return {"size": 3, "best_ic": 0.1}


class _Logger:
    def record(self, k, v):
        pass


class _Core:
    pool = _FakePool()


class _Env:
    unwrapped = _Core()


class _VecEnv:
    envs = [_Env()]


class _FakeModel:
    def __init__(self):
        self.saves = []
        self.logger = _Logger()
        self.num_timesteps = 0
        self._env = _VecEnv()

    def save(self, path):
        self.saves.append(path)

    def get_env(self):
        return self._env


def _callback(save_freq):
    cb = EvalCallback(tempfile.mkdtemp(), [object()], verbose=0, save_freq=save_freq)
    model = _FakeModel()
    cb.model = model
    return cb, model


def test_save_freq_controls_model_checkpoints():
    for freq, expected in [(1, 6), (2, 3), (3, 2)]:
        cb, model = _callback(freq)
        for i in range(1, 7):
            cb.num_timesteps = i * 2048
            cb._on_rollout_end()
        assert len(model.saves) == expected


def test_pool_json_written_every_rollout():
    """因子池 JSON 不受 save_freq 影响，每个 rollout 都写。"""
    cb, model = _callback(save_freq=5)
    directory = cb.save_path
    for i in range(1, 4):
        cb.num_timesteps = i * 2048
        cb._on_rollout_end()
    jsons = [f for f in os.listdir(directory) if f.endswith("_pool.json")]
    assert len(jsons) == 3
    with open(os.path.join(directory, jsons[0])) as f:
        assert json.load(f)["size"] == 3


def test_save_freq_clamped_to_one():
    """save_freq<=0 被夹到 1，不会出现除零或不保存。"""
    cb, model = _callback(save_freq=0)
    assert cb.save_freq == 1
    cb.num_timesteps = 2048
    cb._on_rollout_end()
    assert len(model.saves) == 1
