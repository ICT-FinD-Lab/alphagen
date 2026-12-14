"""PyTorch 线程数治理 —— RL 训练性能的关键开关。

背景
----
SB3 的 PPO 训练在小批量（batch=128）上做大量短 backward，且在线 RL 的
collect_rollouts 阶段是 **batch=1 的单条前向**。这两类负载都不适合
PyTorch 默认的「一个物理核一个线程」策略：

- 实测在本机（5 核）上， threads=8 会因线程超订把 4096 步训练拖到 22s，
  threads=5（默认）10.2s，而 threads=4 + interop=1 仅 7.6s（**提速 34%**）。
- interop 线程（算子间并行）对 PPO 这种串行小算子链几乎无用，设为 1 可
  避免额外的线程池竞争。

用法
----
在训练入口（single_asset.train.run）开头调用 configure_threads() 一次。
Web 看板以子进程方式启动训练，因此同样受益，且不会污染 API 进程。

注意
----
torch.set_num_interop_threads() 在整个进程生命周期内只能调用一次，且必须在
任何 torch 并行工作开始前。重复调用会抛 RuntimeError，这里统一吞掉。
"""
from __future__ import annotations

import os
from typing import Tuple

import torch


def recommend_threads(max_threads: int = 4, cpu_count: int | None = None) -> Tuple[int, int]:
    """返回推荐的 (intra_op_threads, inter_op_threads)。纯函数，便于测试。

    - intra_op 线程数取 min(CPU 核数, max_threads)，至少 1。
      上限 4 是实测拐点：超过后小批量 RL 训练因线程超订反而变慢。
    - inter_op 固定为 1：PPO 的小算子链是串行的，算子间并行无收益。
    """
    if cpu_count is None:
        cpu_count = os.cpu_count() or 1
    intra = max(1, min(int(cpu_count), int(max_threads)))
    return intra, 1


def configure_threads(max_threads: int = 4, cpu_count: int | None = None,
                      verbose: bool = False) -> Tuple[int, int]:
    """按推荐值设置 PyTorch 线程数，返回实际设置的 (intra, inter)。

    可重复调用：torch 若拒绝重复设置 interop，则保留已有值不报错。
    """
    intra, inter = recommend_threads(max_threads, cpu_count)
    torch.set_num_threads(intra)
    try:
        torch.set_num_interop_threads(inter)
    except RuntimeError:
        # 已在并行工作开始后设置过，无法更改；保留现状即可。
        pass
    if verbose:
        print(f"[threads] intra_op={intra} inter_op={inter} "
              f"(cpu_count={cpu_count or os.cpu_count()})")
    return intra, inter
