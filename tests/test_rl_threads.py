"""RL 线程治理契约测试。

守护线程数决策逻辑：小批量 RL 训练在小核数上最优，多核机器上必须设上限防超订。
"""
import pytest

from alphagen.utils.threads import recommend_threads, configure_threads


def test_recommend_caps_at_max_threads():
    """CPU 核数远超上限时，intra 线程必须被限制（防超订拖慢 RL）。"""
    assert recommend_threads(4, 64) == (4, 1)
    assert recommend_threads(8, 128) == (8, 1)


def test_recommend_respects_small_cpu_count():
    """核数少于上限时按实际核数，且至少 1。"""
    assert recommend_threads(4, 2) == (2, 1)
    assert recommend_threads(4, 1) == (1, 1)


def test_recommend_interop_always_one():
    """inter-op 线程恒为 1（PPO 小算子链串行，算子间并行无收益）。"""
    for cpu in (1, 4, 32, 256):
        _, inter = recommend_threads(4, cpu)
        assert inter == 1


def test_recommend_zero_cpu_fallback():
    """cpu_count=0 等异常值退化为至少 1 线程。"""
    assert recommend_threads(0, 0) == (1, 1)


def test_configure_threads_is_idempotent():
    """重复调用不抛异常（interop 只能设一次，需吞掉 RuntimeError）。"""
    a = configure_threads(max_threads=4, cpu_count=8)
    b = configure_threads(max_threads=4, cpu_count=8)
    assert a == b == (4, 1)
