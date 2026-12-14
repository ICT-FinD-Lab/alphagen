# research/ —— 原论文基线存档

本目录保存 AlphaGen 原论文（KDD 2023）的**横截面选股 GP 基线**脚本，仅供研究对照，**不参与主链路**。

## 与主链路的关系

平台只保留 4 种算法：**RL / GP / LLM / Alpha158+LightGBM**，全部支持单标的 + 横截面双口径。
其中主链路的 GP 已改用 **PyPI 官方 `gplearn==0.4.3`** 实现（`single_asset/gp_gplearn.py`），
不再使用自研 GP 循环，也不需要 qlib 数据。日常因子挖掘请直接用：

```bash
python -m single_asset.all_methods --method gp  --data <数据.csv> --mode single|cross
python -m single_asset.all_methods --method llm --data <数据.csv> --mode single|cross
```

## 目录内容

| 文件 | 说明 | 依赖 | 状态 |
|---|---|---|---|
| `gp.py` | 原论文 GP 基线（横截面、gplearn） | `gplearn==0.4.3` + 本地 qlib 数据 | 算法存档，需 qlib 数据 |

## 说明

- 原脚本依赖仓库内拷贝的第三方源码（`gplearn/`、`dso/`），为降低维护成本源码拷贝已移除。
- `gp.py` 已适配 PyPI 官方 `gplearn==0.4.3`：官方 `fit` 无 `callback` 参数，故改为训练完成后统一落盘一次结果。它与原论文一样用「字符串表达式终端」技巧，依赖修改版 gplearn 的行为，**官方原版 fit 强制数值输入，故该脚本仅作存档**，实际 GP 请用主链路 `single_asset/gp_gplearn.py`。
- 原 DSO 基线（`dso.py`）已删除：官方 TF 版死绑 `tensorflow==1.14/numpy≤1.19`，官方 PyTorch 重构版仍锁 `numpy==1.19.5/numba==0.53.1` 且需 Cython 编译，均无法在 Python 3.11 + numpy 2.x 环境安装；且其为通用数值符号回归框架，与本项目 IC 评价/表达式体系不兼容。平台不再提供 DSO 方法。
- 存档脚本为横截面口径（`QLibStockDataCalculator`），需 `AG_QLIB_DATA` 指向本地 qlib 数据，与主链路的时序/横截面 IC 评价不同。
