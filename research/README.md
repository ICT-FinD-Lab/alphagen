# research/ —— 原论文基线存档

本目录保存 AlphaGen 原论文（KDD 2023）的两种**横截面选股基线**脚本，仅供研究对照，**不参与单标的挖掘主链路**。

主链路的 GP / DSO 已由 `single_asset/all_methods.py` 自研实现（`run_gp` / `run_dso`），无需任何第三方符号回归库、无需 qlib 数据。日常基线对比请直接用：

```bash
python -m single_asset.all_methods --method gp     # 遗传规划基线
python -m single_asset.all_methods --method dso    # 深度符号回归（束搜索）基线
```

## 目录内容

| 文件 | 说明 | 依赖 | 可在当前环境运行 |
|---|---|---|---|
| `gp.py` | 原论文 GP 基线（gplearn 遗传规划） | `pip install gplearn==0.4.3` + 本地 qlib 数据 | 需 qlib 数据 |
| `dso.py` | 原论文 DSO 基线（TensorFlow 版深度符号回归） | tensorflow==1.14 / numpy≤1.19 / Python≤3.7 | 否（需独立 py3.8 环境） |

## 说明

- 这两个脚本原依赖仓库内拷贝的第三方源码（`gplearn/`、`dso/`）。为降低维护成本，源码拷贝已从版本库移除，改为按上述方式引入依赖。
- `gp.py` 已适配 PyPI 官方 `gplearn==0.4.3`（原本地修改版为 0.5.dev0）：官方 `fit` 无 `callback` 参数，故改为训练完成后统一落盘一次结果。
- `dso.py` 因上游死绑旧版 TensorFlow，无法在 Python 3.11 安装；保留源码作算法存档，若要运行请建独立 `python3.8 + tensorflow==1.14` 环境并安装原版 DSO（`pip install -e <dso 源码>`）。
- 两者均为横截面口径（`QLibStockDataCalculator`），需 `AG_QLIB_DATA` 指向本地 qlib 数据，与单标的时序 IC 评价不同。
