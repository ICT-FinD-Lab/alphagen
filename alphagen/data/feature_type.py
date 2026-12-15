"""核心特征枚举与数据容器类型协议。

历史背景：FeatureType 与 StockData 原定义在 alphagen_qlib/stock_data.py。
项目已移除冒牌 qlib 依赖，数据底座改为 single_asset 的鸭子类型容器
（SingleAssetData / PanelData）。本模块把主链路真正需要的两样东西独立出来：

- FeatureType：11 个行情特征枚举。0..5 数值与原定义完全一致（OHLCV+VWAP，向后兼容），
  6..9 为派生字段（成交额/收益率/换手率代理/复权价），10 为真实波幅 TR（无窗口派生，
  供 Mean/Ema 等滚动算子组合出任意窗口 ATR），全部可由 OHLCV 派生，
  供表达式引擎、token、GP、Alpha158、Web 共用，是整个项目唯一的真相源。
- StockData：一个 typing.Protocol，仅用于 expression.py 的函数签名类型注解。
  运行时不做 isinstance 检查，因此任何提供同名属性的容器（单标的/横截面）
  都满足该协议；这保留了原项目"鸭子类型适配"的设计，同时对静态类型友好。

不包含任何 qlib / pandas 数据加载逻辑——那些属于已删除的实验脚本。
"""

from __future__ import annotations

from enum import IntEnum
from typing import Protocol, runtime_checkable

import torch


class FeatureType(IntEnum):
    """行情特征枚举。

    0..5 数值与原 alphagen_qlib.stock_data.FeatureType 完全一致（保证历史表达式兼容），
    6..9 为本轮新增的市场微观结构字段，均可从 OHLCV(+VWAP) 派生，缺列时自动回退：

    - AMOUNT        : 成交额 close×volume（CSV 有 amount/turnover 列时优先用真实值）
    - RETURN        : 日收益率 close[t]/close[t-1]-1（首日 0）
    - TURNOVER_RATE : 换手率；有 turnover_rate 列用真实值，否则量比 volume/MA(volume,20)
    - ADJ_CLOSE     : 复权收盘价；有 adj_close 列用真实值，否则回退 close
    - TR            : 真实波幅 max(H-L, |H-C_prev|, |L-C_prev|)，首行退化为 H-L。
      无窗口参数（点级派生），ATR(N) 由 Mean/Ema($tr,N) 等滚动算子组合得到，
      这样窗口可由前端/表达式自由指定，而非焊死在数据列里。
    """

    OPEN = 0
    CLOSE = 1
    HIGH = 2
    LOW = 3
    VOLUME = 4
    VWAP = 5
    AMOUNT = 6
    RETURN = 7
    TURNOVER_RATE = 8
    ADJ_CLOSE = 9
    TR = 10


@runtime_checkable
class StockData(Protocol):
    """表达式引擎对数据容器的最小接口契约（鸭子类型）。

    evaluate() 只依赖下列属性，单标的容器 SingleAssetData 与横截面容器 PanelData
    均满足。定义成 Protocol 是为了让类型注解有明确归属，避免再依赖已删除的
    alphagen_qlib 包；运行时不会据此做类型判断。
    """

    data: torch.Tensor                 # [T, F, N] 特征张量
    max_backtrack_days: int            # 可用回看天数
    max_future_days: int               # 预留的未来天数（防未来函数）
    n_days: int                        # 有效评估天数
    n_stocks: int                      # 标的数（单标的为 1）

    def __getitem__(self, slc: slice) -> "StockData": ...
