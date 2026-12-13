"""单标的（股票/期货/ETF/加密）因子挖掘适配层。

不改动 alphagen 原代码，通过“鸭子类型”提供与原 StockData 同名的接口，
让 expression / tree / env / policy / alpha_pool 全部原样复用。

核心改动只有两处：
  1) data.py       —— 单标的数据容器（去掉横截面，股票维=1）
  2) calculator.py —— 时序 IC 评价体系（替换按天横截面 IC）
"""
from .data import (
    SingleAssetData, read_frame, load_data, load_csv, load_parquet,
)
from .calculator import TimeSeriesAlphaCalculator
