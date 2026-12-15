> **📦 历史归档文档**：本文件是项目 README 在「归档式精简」之前的**完整原文**（801 行），
> 逐字保留所有历次迭代的决策记录、性能优化明细、测试清单与 API 说明，信息 100% 未删减。
> 当前主文档请见 [README.md](README.md)（精简版，聚焦上手与常用入口）。需要查证某轮改造的
> 来龙去脉、某项优化的实测数据或完整测试覆盖清单时，回到本文件检索即可。
>
> 归档时间：2026-12-15。此后 README 的重大变更仍会按需同步到本文件，但日常精简不再改动此处。

---

# AlphaGen Studio（中文版）

<p align="center">
    <img src="images/logo.jpg" width=275 />
</p>

> **一句话介绍**：AlphaGen 是一个「用强化学习自动生成数学公式选股因子（公式化 Alpha）」的开源研究项目。本项目在其之上做了**面向单标的（股票 / 期货 / ETF / 加密货币）的因子挖掘改造**，保留 **3 种自动挖掘方法（RL / GP / LLM）与 2 种对照基线（Alpha158+LightGBM / Naive 买入持有）**并让**每种都支持单标的时序 IC 与横截面面板 IC 双口径**（`--mode single|cross`），配套**前后端分离的可视化看板 AlphaGen Studio**，让零基础用户也能在网页上完成「准备数据 → 配置参数 → 挖掘因子 → 评估 → 回测验证」的完整闭环。

本仓库代码源自论文 [*Generating Synergistic Formulaic Alpha Collections via Reinforcement Learning*](https://dl.acm.org/doi/10.1145/3580305.3599831)（KDD 2023 ADS track），并包含后续扩展工作 [HARLA](https://doi.org/10.1007/S11704-025-41061-5)（Frontiers of Computer Science 2026）。

- 原始项目：<https://github.com/ICT-FinD-Lab/alphagen>
- 本 fork（持续改造版）：<https://github.com/huyonghao/alphagen>

> **重要维护约定**：本项目以本 README 为**唯一权威总入口**。任何对项目功能、参数、目录、依赖、API 的调整，都**必须同步更新本 README**（详见文末「维护约定」章节）。

---

## 目录

1. [这个改造版做了什么](#1-这个改造版做了什么)
2. [核心概念速览（大白话）](#2-核心概念速览大白话)
3. [目录结构全览](#3-目录结构全览)
4. [快速开始](#4-快速开始)
5. [数据来源与格式](#5-数据来源与格式)
6. [五种方法：3 挖掘 + 2 基线（全部双口径）](#6-五种方法3-挖掘--2-基线全部双口径)
7. [强化学习「换脑子」](#7-强化学习换脑子)
8. [Web 看板 AlphaGen Studio](#8-web-看板-alphagen-studio)
9. [配置体系与参数生效链路](#9-配置体系与参数生效链路)
10. [回测](#10-回测) — [10.1 算子/特征扩展与日志可观测性](#101-算子--特征扩展与日志可观测性) — [10.2 同花顺 fuyao 真实行情接入](#102-同花顺-fuyao-真实行情接入) — [10.3 ATR 架构决策](#103-atr-的架构决策拆成点级特征--滚动算子) — [10.4 Alpha158 全因子入库决策](#104-alpha158-全因子入库决策算子预设而非新特征) — [10.5 方法分类与 Naive 买入持有基线](#105-方法分类与-naive-买入持有基线) — [10.6 全链路表达歧义审计](#106-全链路表达歧义审计) — [10.7 收益/回撤指标落盘与三页对比](#107-收益回撤指标落盘与三页对比)
11. [研究存档与第三方源码清理](#11-研究存档与第三方源码清理)
12. [依赖说明](#12-依赖说明)
13. [文档导航](#13-文档导航)
14. [引用与致谢](#14-引用与致谢)
15. [维护约定](#15-维护约定)
16. [自动化测试](#16-自动化测试)

---

## 1. 这个改造版做了什么

原版 AlphaGen 面向**横截面选股**：在某一交易日，把全市场股票按因子值排序，评价因子能否区分「未来涨得多」与「涨得少」的股票（横截面 IC）。这套方法依赖 Qlib + 本地全市场行情，门槛高，且无法直接用于单个标的。

本 fork 的核心改造如下：

| 维度 | 原版 AlphaGen | 本改造版 AlphaGen Studio |
|---|---|---|
| 挖掘对象 | 全市场股票横截面 | **单标的**（股票 / 期货 / ETF / 加密）与**多标的横截面面板**，二者可切换 |
| 数据来源 | Qlib 本地二进制行情 + baostock | **CSV / Parquet / Feather**；single=单文件 OHLCV，cross=long 面板 CSV |
| 评价指标 | 横截面 IC / RankIC | **时序 IC / RankIC / ICIR / Newey-West t**（single）与**横截面 IC / RankIC**（cross，与原版 Qlib 口径一致） |
| 方法体系 | RL（PPO）+ LLM + 外部 GP/DSO 基线 | **5 种方法、明确分两类，全部支持单标的 + 横截面双口径**：挖掘（RL / GP 官方 gplearn / LLM）+ 基线（Alpha158+LightGBM / Naive 买入持有）。基线是对照 benchmark，不是代码基类 |
| 策略网络 | LSTM | **LSTM / Transformer / Decoder 可切换（「换脑子」）** |
| 使用方式 | Python 脚本命令行 | **命令行 + Web 可视化看板（FastAPI + React）** |
| 参数调整 | 改代码 / 命令行 | **前端表单可设置全部参数，且真实生效** |
| 第三方源码 | 仓库内拷贝 gplearn / dso 源码树 | **已删除源码拷贝**；GP 改用 PyPI 官方 gplearn 0.4.3，DSO 已移除 |

**一句话理解改造的关键**：表达式引擎的数据张量本就是 `[时间 T, 特征 F, 标的 N]`——**横截面是原生形态（N>1），单标的是 N=1 的特例**。所以本项目在原有「时序 IC」（单标的，因子值高的日子之后是否真涨）之外，补回了「横截面 IC」（多标的，今天因子值高的股票未来是否涨更多），并用同一个开关 `--mode single|cross` 让**所有方法共享同一套表达式、因子池与搜索逻辑**，仅替换 IC 计算器（实现见 `single_asset/calculator.py` 的 `TimeSeriesAlphaCalculator` 与 `CrossSectionAlphaCalculator`，面板容器见 `single_asset/panel_data.py`）。

---

## 2. 核心概念速览（大白话）

新人不必一开始读懂所有代码，先建立下面这套 mental model（心智模型）：

| 概念 | 大白话解释 | 代码位置 |
|---|---|---|
| **因子 / Alpha** | 一个能用行情数据算出来的数值信号，用来预测未来涨跌。比如「20 日收益率」就是一个因子 | `alphagen/data/expression.py` |
| **表达式树** | 把因子写成一棵运算树，例如 `Sub(Div(Ref($close,20),$close),1)` 表示「20 日前收盘价 / 今天收盘价 − 1」 | `alphagen/data/tree.py`、`parser.py` |
| **算子（Operator）** | 树上的运算节点：44 个，含 `Add/Sub/Mul/Div`、`Ref/Mean/Std/Delta/Corr/EMA`、`Sqrt/Inverse/Sin/Cos/Mod/ArgMax/ArgMin/Beta` 与 Alpha158 缺口算子 `Slope/Rsquare/Resi/Quantile20/Quantile80/TSRank/IdxMax/IdxMin` | `alphagen/data/expression.py`、`alphagen/config.py` |
| **特征字段（Feature）** | 表达式可用的行情通道：11 个，OHLCV+VWAP + 派生 `$amount/$return/$turnover_rate/$adj_close` + 点级真实波幅 `$tr`（均可由 OHLCV 派生，缺列自动回退；Alpha158 不扩通道） | `alphagen/data/feature_type.py`、`single_asset/data.py` |
| **时序 IC** | 单标的口径：把每天当样本，因子值序列与「未来收益」序列的相关系数，越高说明因子越有效 | `single_asset/calculator.py` 的 `TimeSeriesAlphaCalculator` |
| **横截面 IC** | 多标的口径：每天对所有标的的因子值与未来收益求一次相关，再对时间平均（原版 Qlib 口径，数值已对齐） | `single_asset/calculator.py` 的 `CrossSectionAlphaCalculator` |
| **双口径开关** | `--mode single\|cross`：所有方法共用同一套表达式/因子池/搜索逻辑，只替换 IC 计算器与数据容器 | `single_asset/engine.py`、`single_asset/panel_data.py` |
| **因子池（AlphaPool）** | 挖掘过程中保留下来的一批优质因子，用线性组合成一个更强的综合因子，并去冗余（L1 正则 + mutual IC 抑制重复） | `alphagen/models/linear_alpha_pool.py` |
| **搜索方法** | 在「表达式空间」里找好因子的方式：强化学习（RL，MaskablePPO）、遗传规划（GP，官方 gplearn）、LLM 迭代 | `single_asset/train.py`、`single_asset/all_methods.py`、`single_asset/gp_gplearn.py` |
| **Alpha158 因子库** | Qlib 经典手工因子集（158 个价量因子）：`alpha158.py` 是 pandas 快内核（喂 LGBM 基线），`alpha158_official.py` 同时派生 158 条可解析 AlphaGen 表达式，前端「示例」Tab 可一键载入任意因子到实验室/回测 | `single_asset/alpha158.py`、`alpha158_official.py` |
| **Alpha158 + LightGBM 基线** | ★ 强监督学习基线：把 158 个手工因子当特征训练 LightGBM 预测未来收益，样本外 IC 与挖掘方法**同口径可直接比**——用来回答「挖出的因子能否超过机器学习基线」 | `single_asset/alpha158_lgbm.py` |
| **Naive 买入持有基线** | ★ 最朴素对照：样本外起点买入后一直不动，不预测不调仓；恒定信号 IC 恒为 0，用收益/夏普/最大回撤衡量「不折腾」下限——检验挖掘策略是否真的跑赢买入不动 | `single_asset/naive_baseline.py` |
| **动作屏蔽（Action Mask）** | 强化学习按前缀语法一步步拼表达式，屏蔽掉不合法的下一步，保证生成的公式一定合法 | `alphagen/rl/env/core.py` |
| **MaskablePPO** | 带动作屏蔽的 PPO 强化学习算法（来自 sb3_contrib），是原论文的核心 | `single_asset/train.py` |

**全链路闭环**：

```
数据(CSV/Parquet) → 表达式(算子拼公式) → 时序IC评价 → 因子池(组合+去冗余)
        ↑                                                        │
        └──────────── 搜索方法(RL / 官方gplearn GP / LLM) 根据 IC 反馈不断生成新公式 ─┘

产出因子池 → 表达式实验室复评 → 策略回测验证 → 方法横向对比
```

---

## 3. 目录结构全览

```
alphagen/
├── alphagen/                  # 核心库：表达式、算子、解析器、因子池、RL 环境、策略网络
│   ├── config.py              #   全局常量与算子集合（支持 AG_* 环境变量覆盖）
│   ├── data/                  #   expression / parser / tree / tokens / calculator
│   │   └── feature_type.py    #   ★ FeatureType 枚举 + StockData 协议（鸭子类型契约，唯一真相源，零 qlib 依赖）
│   ├── models/                #   alpha_pool / linear_alpha_pool（MseAlphaPool、MeanStdAlphaPool）
│   ├── rl/                    #   env/core、env/wrapper（动作屏蔽）、policy（LSTM/Transformer/Decoder）
│   └── utils/                 #   相关性（向量化 average-rank 秩 + 向量化 Pearson）、日志、随机种子、pytorch 工具、RL 线程治理(threads.py)、结构化挖掘日志(mining_log.py)
├── single_asset/              # ★ 挖掘核心（自研，主链路；single/cross 双口径）
│   ├── data.py                #   CSV/Parquet/Feather 读取，单标的数据容器(N=1)，列名归一化(COLUMN_ALIASES 单一真相源)
│   ├── validate.py            #   ★ 导入即校验：pandera 官方 schema 做数值/范围校验 + 双口径体检，返回 usable/errors/warnings/stats
│   ├── panel_data.py          #   ★ 横截面面板容器：long 面板 -> [T,F,N] 张量(N>1)，满足 StockData 接口
│   ├── calculator.py          #   ★ TimeSeries(时序IC/ICIR/NW-t) + CrossSection(横截面IC/RankIC) 双计算器
│   ├── engine.py              #   SharedContext：按 mode 装配数据+计算器+因子池，随机/变异表达式
│   ├── gp_gplearn.py          #   ★ GP：官方 gplearn SymbolicRegressor + 表达式树翻译入池（双口径）
│   ├── all_methods.py         #   GP / LLM 两方法的统一 CLI 入口（均支持 --mode；RL 在 train.py）
│   ├── train.py               #   ★ RL（MaskablePPO）训练入口（支持 --mode single|cross）
│   ├── alpha158.py            #   Alpha158 因子计算库（158 个手工因子，供 LGBM 基线使用）
│   ├── alpha158_official.py   #   ★ Qlib 官方 Alpha158DL 公式定义 + 158 条 AlphaGen 前缀表达式派生（单一真相源）
│   ├── alpha158_lgbm.py       #   ★ Alpha158 + LightGBM 强基线：手工因子喂 GBDT，样本外 IC 同口径可比
│   ├── naive_baseline.py      #   ★ Naive 买入持有基线：OOS 起点买入后不动，收益/夏普/回撤对照
│   ├── trade_metrics.py       #   ★ 统一「信号→仓位→净值→收益/回撤」纯函数，供各方法落盘与回测页共用
│   └── smoke_test.py          #   最小全链路自检示例
├── web/                       # ★ 前后端分离可视化看板 AlphaGen Studio
│   ├── api/                   #   FastAPI 后端
│   │   ├── main.py            #     所有 REST API（数据/表达式/训练/因子池/回测/对比/配置）
│   │   ├── catalog.py         #     后端能力目录：把全部可调参数结构化描述给前端
│   │   ├── config_store.py    #     运行时全局配置持久化（runtime_config.json → AG_* 环境变量）
│   │   ├── fuyao.py           #     ★ 同花顺金融数据服务取数：标的检索 + 历史K线（urllib 零新依赖；参数/key 仅前端传入，零环境变量读取）
│   │   ├── runlog.py          #     ★ 回测执行轨迹 StageTracer + 中间量快照 make_trace
│   │   └── demo/              #     示例数据、示例因子池、训练任务日志
│   ├── frontend/              #   React + Vite + TypeScript + Tailwind + shadcn 前端
│   │   ├── src/pages/         #     8 个页面：总览/数据/配置/挖掘/因子池/实验室/回测/对比
│   │   ├── src/lib/api.test.ts #    前端单测：校验报告错误解析与透传（vitest）
│   │   ├── src/pages/Data.test.tsx # 前端单测：校验报告展示（非法/合格数据）
│   │   ├── src/pages/Logging.test.tsx # 前端单测：日志着色/结构化日志渲染/回测轨迹
│   │   ├── src/pages/FuyaoCard.test.tsx # 前端单测：同花顺 fuyao 卡片状态/参数渲染/检索/拉取回调
│   │   └── src/test/setup.ts  #     vitest 全局初始化（jsdom + jest-dom）
│   └── start.sh               #   一键启动前后端
├── docs/                      # 全套中文 HTML 文档（项目分析、改造指南、教学指南、审计报告等）
├── tests/                     # ★ 后端单元测试（pytest）：数据校验/命令透传/API/前后端覆盖契约
│   ├── conftest.py            #   确定性测试数据构造夹具（规范/各类不规范 OHLCV）
│   ├── test_validate.py       #   数据导入校验全部边界（非法数据入口拦截）
│   ├── test_edge_cases.py     #   ★ 边界专项：inf/NaN/空数据/阈值临界/404/日期越界/缺省参数
│   ├── test_command_build.py  #   命令构建 + 参数真实消费 + 脚本 flag 接受度
│   ├── test_api.py            #   FastAPI 端点（上传拦截/校验端点/关键回归）
│   ├── test_gp_gplearn.py     #   官方 gplearn GP 引擎（树翻译/非法输入/双口径端到端）
│   ├── test_llm_sdk.py        #   官方 openai SDK（调用路径/base_url/响应解析/空响应拒绝）
│   ├── test_correlation_scipy.py # scipy 官方统计交叉验证（秩/Pearson/Spearman，含 NaN/并列）
│   ├── test_perf_optimizations.py # 性能优化等价性（坐标下降最优性 + 向量化秩次与 scipy 逐元素一致）
│   ├── test_alpha158_official.py # Qlib 官方 Alpha158 公式契约（158 因子名集合 + 数值语义）
│   ├── test_alpha158_expressions.py # ★ Alpha158 158 条表达式可解析 + 与 pandas 内核逐因子数值等价 + 不扩 FeatureType
│   ├── test_policy_positional.py # 官方位置编码公式 + 策略网络"换脑子"工厂契约
│   ├── test_rl_threads.py     #   RL 线程治理（CPU 核数决策/上限/幂等）
│   ├── test_rl_action_mask_cache.py # 动作掩码缓存（同状态命中/变状态失效/校验只算一次）
│   ├── test_rl_save_freq.py   #   RL 模型保存频率（save_freq + 因子池 JSON 始终写）
│   ├── test_rl_transformer_perf.py # Transformer 专项提速（padding 裁剪等价 + masked 池化正确性 + 工厂装配）
│   ├── test_eval_cache.py     #   求值缓存（开关数值一致 + 命中不重算 + clone 隔离 + 单标的/横截面）
│   ├── test_gp_rolling_vectorized.py # GP 预计算滚动向量化（sliding_window_view 与逐行等价）
│   ├── test_alpha158_speed.py #   Alpha158 滚动算子向量化等价（slope/rsquare/resi/idxmax/idxmin）
│   ├── test_api_config_backtest.py # 白金迭代：config 三端点 + backtest 边界（负净值复数修复）
│   ├── test_pool_baseline_visibility.py # 白金迭代：强基线结果入池列表 + oos_ic 映射 + 降级展示
│   ├── test_train_stop_race.py #   白金迭代：停止训练状态竞态（stopped 不被 rc 覆盖）
│   ├── test_restore_tasks.py  #   白金迭代：服务重启僵尸任务恢复（running→interrupted）
│   ├── test_api_security.py   #   白金迭代：路径遍历净化 + n_days 上限 + 上传大小限制
│   ├── test_operators_expansion.py # 算子扩展：6 启用 + 8 新增的数值正确性/解析/三处一致
│   ├── test_feature_fields.py #   新特征字段：5 字段派生(含 $tr 真实波幅) + 真实列优先 + 横截面分组 + 11 通道端到端 + ATR 表达式组合
│   ├── test_logging_enhancements.py # 日志增强：结构化格式/回测轨迹/日志下载端点
│   ├── test_fuyao.py           #   同花顺 fuyao：信封/字段映射/key安全/日期/端点落盘与路径穿越
│   ├── test_alpha158_expressions.py # Alpha158 全因子：158 条表达式可解析 + 与 pandas 内核数值/掩码等价 + 三处目录一致
│   ├── test_naive_baseline.py  #   Naive 基线：净值指标 + 单标的/横截面买入持有 + CLI 落盘
│   └── test_coverage_contract.py # 前后端全覆盖契约（AGENTS.md 第二铁律守护）
├── pytest.ini                 # pytest 配置（隔离损坏的第三方插件）
├── requirements.txt           # Python 依赖（精简后仅主链路所需，Python 3.11 可用最新版）
└── README.md                  # 本文档（项目唯一权威总入口）
```

---

## 4. 快速开始

### 4.1 环境要求

- Python **3.11**（numpy 锁定 2.4.6；绝对最新版 numpy 2.5.5 要求 Python ≥ 3.12）
- Node.js 22 + pnpm（仅前端看板需要）

### 4.2 安装

```bash
cd alphagen
pip install -r requirements.txt

# 前端依赖（仅看板 / 前端测试需要）
cd web/frontend && pnpm install && cd ../..
```

**安装后先跑测试确认环境健康**（非法数据校验、参数透传、前后端覆盖契约均有自动化守护）：

```bash
python -m pytest tests/ -q          # 后端 296 项单元测试（含边界专项 + 官方 GP/LLM/IC/scipy/pandera/Alpha158 契约 + 性能优化等价性 + RL/Transformer 性能专项 + 求值缓存/GP滚动/Alpha158向量化等价性 + 白金迭代 config/backtest/基线可见性/任务生命周期/API安全 + 算子扩展/新特征字段/日志增强 + 同花顺 fuyao 取数 + 参数前端真相源守护 + ATR($tr 派生/横截面分组/表达式组合) + Alpha158 全因子表达式解析/数值等价 + Naive 买入持有基线净值/双口径/CLI + 方法分类契约 + 全链路表达歧义修复守护 + 收益/回撤指标落盘与三页对比 + LGBM single/cross 落盘守护）
cd web/frontend && pnpm test        # 前端 49 项单元测试（vitest，含涨红跌绿配色工具守护）
```

### 4.3 方式一：命令行挖掘（最快上手）

```bash
# 先跑最小全链路自检，确认环境 OK
PYTHONPATH=. python -m single_asset.smoke_test

# 挖掘算法（共用一套数据/因子池/IC 评价），任选其一；--mode 切换口径
python -m single_asset.all_methods --method gp  --data <你的数据.csv> --steps 2000   # GP：官方 gplearn，单标的时序 IC
python -m single_asset.all_methods --method llm --data <你的数据.csv> --steps 2000   # LLM：纯 LLM 迭代
python -m single_asset.train --data <你的数据.csv>                                   # RL：MaskablePPO（详见 §4）

# 基线①：Alpha158 + LightGBM（强基线，样本外 IC 与挖掘同口径）
python -m single_asset.alpha158_lgbm --mode single --data <你的数据.csv>

# 基线②：Naive 买入持有（样本外起点买入后一直不动，用收益/夏普/回撤对照）
python -m single_asset.naive_baseline --mode single --data <你的数据.csv>

# 同一算法切到横截面：long 面板 CSV + --mode cross（5 种方法通用）
PYTHONPATH=. python -m single_asset.all_methods --method gp --mode cross --data <面板.csv> \
    --min_stocks 5 --steps 2000

# 强化学习（MaskablePPO，最优化路径，支持换脑子；同样支持 --mode cross）
PYTHONPATH=. python -m single_asset.train --data <你的数据.csv> --target_horizon 5 \
    --policy lstm --steps 100000
PYTHONPATH=. python -m single_asset.train --data <面板.csv> --mode cross --min_stocks 5 --steps 100000

# Alpha158 基线（Qlib 经典 158 因子，用作对比）
PYTHONPATH=. python -m single_asset.alpha158 --mode single --data <你的数据.csv>   # 单标的时序 IC
PYTHONPATH=. python -m single_asset.alpha158 --mode cross  --data <面板.csv>       # 横截面 long 面板

# ★ Alpha158 + LightGBM 强基线（检验挖掘能否超过机器学习基线；样本外 IC 与上面同口径）
PYTHONPATH=. python -m single_asset.alpha158_lgbm --mode single --data <你的数据.csv> --target_horizon 5
PYTHONPATH=. python -m single_asset.alpha158_lgbm --mode cross  --data <面板.csv> --num_leaves 31 --n_estimators 200

# ★ Naive 买入持有基线：OOS 首日买入后不动（横截面=等权买入全部标的）
PYTHONPATH=. python -m single_asset.naive_baseline --mode single --data <你的数据.csv> --oos_start 2024-01-01
PYTHONPATH=. python -m single_asset.naive_baseline --mode cross  --data <面板.csv>
```

查看全部参数：`python -m single_asset.all_methods -h`、`PYTHONPATH=. python -m single_asset.train --help`、`python -m single_asset.alpha158 -h`、`python -m single_asset.alpha158_lgbm -h`、`python -m single_asset.naive_baseline -h`。

### 4.4 方式二：Web 看板（推荐新人）

```bash
# 一键启动：后端 http://localhost:8000，前端 http://localhost:5173
bash web/start.sh
```

浏览器打开 <http://localhost:5173>。后端 API 文档在 <http://localhost:8000/docs>。

如果没有数据，可在看板「数据管理」页用**几何布朗运动**一键生成示例 OHLCV（CSV/Parquet）、或用**同花顺金融数据服务（fuyao）**按标的检索后拉取真实历史 K 线（含真实成交额 `amount`；需 API Key，见下文），或直接点挖掘使用内置示例数据。

停止服务：

```bash
pkill -f 'uvicorn web.api.main' ; pkill -f 'vite'
```

### 4.5 产物位置

- 因子池 JSON：`--save_dir` 指定目录（默认 `./out/single_asset/`），命令行方法输出 `<method>_pool.json`，RL 方法每个 checkpoint 保存一份 `_pool.json`
  - 字段由 `LinearAlphaPool.to_json_dict()` 统一序列化：`exprs`（表达式）、`weights`（组合权重）、`ics_ret`（每条因子 IC）、`best_ic_ret`（最佳组合 IC）、`eval_cnt`（评估次数）。这些字段供 Web「因子池」页面（`/api/pool/detail`）展示，其中 IC 字段缺失会使前端 IC 列显示为「—」；`NaN/Inf` 会被安全写为 `null`，保证浏览器可正常解析。
- RL 模型 checkpoint：与因子池同目录，兼容 stable-baselines3
- 看板任务日志：`web/api/demo/tasks/<task_id>.log`

---

## 5. 数据来源与格式

### 5.1 文件格式

`single_asset/data.py` 的 `read_frame()` 按扩展名自动识别：

| 格式 | 扩展名 | 说明 |
|---|---|---|
| CSV | `.csv` / `.csv.gz` / `.txt` | 最常用 |
| Parquet | `.parquet` / `.pq` | 列式存储，需 pyarrow |
| Feather | `.feather` / `.ft` | 需 pyarrow |

**必需列**：`open / high / low / close / volume`（大小写不敏感，支持 `o/h/l/c/v/price` 等别名）。
**可选列**：`date`（或用 DataFrame 索引）、`vwap`（缺失时自动用 `(高+低+收)/3` 近似）。

### 5.1.1 导入即校验（防止「导进来却挖不动」）

看板「数据管理」页与 `/api/data/upload` 会在**导入时**用 `single_asset/validate.py` 按挖掘引擎的真实契约体检数据，而不是只检查能否解析。两种口径**分别评估**，返回结构化报告（`usable / errors / warnings / stats`）：

| 检查项 | 级别 | 说明 |
|---|---|---|
| 必要列缺失 | 阻断 | 单标的需 OHLCV；横截面另需 `date`/`instrument` |
| 非数值 / 负价格 / 负成交量 | 阻断 | 文本、空串、千分位符号、价格≤0 会在 `to_numpy(float32)` 崩溃 |
| 有效行数不足 | 阻断 | 需 > `max_backtrack+max_future`（默认 60+30=90），否则 `n_days<=0` |
| 收盘价恒定 | 阻断 | 无收益波动，无法算 IC |
| 横截面标的 < 2 | 阻断 | 无法计算横截面 IC |
| 样本偏少（<250 行） | 警告 | 能跑但训练/样本外切分后可用样本更少 |
| OHLC 逻辑异常 / 重复日期 / (date,instrument) 重复 / 面板覆盖率 < 50% | 警告 | 数据质量隐患，影响因子有效性 |

- 两种口径都不可用 → **拒绝导入**（HTTP 400），附诊断报告，坏文件不落盘。
- 至少一种可用 → 导入成功并展示报告，给出推荐口径（`single`/`cross`/两者皆可）。
- 对已上传/示例数据可随时点文件行的盾牌图标校验，或调用 `GET /api/data/validate?name=&mode=auto|single|cross`。
- 列名别名表集中在 `data.py` 的 `COLUMN_ALIASES`，读取、面板、校验三处共用，规则不会漂移。

### 5.2 适用标的

同一套代码适用于**股票 / 期货 / ETF / 加密货币**，只需把对应行情存成上述格式：

- A 股股票 / ETF：`akshare` 的 `stock_zh_a_hist(symbol, adjust="hfq")`
- 美股：`yfinance.download(ticker)`
- 国内期货：`akshare` 期货日线接口（需自行拼接连续合约）
- 加密货币：`ccxt` 的 `exchange.fetch_ohlcv(symbol, timeframe)`

### 5.3 横截面面板格式（5 种方法 cross 模式通用）

**全部 5 种方法**（挖掘：RL / GP / LLM；基线：Alpha158+LightGBM / Naive 买入持有）的横截面口径都使用同一份 long 格式面板 CSV/Parquet：

```csv
date,instrument,open,high,low,close,volume,vwap
2019-01-02,A,10.1,10.3,10.0,10.2,1500000,10.15
2019-01-02,B,25.0,25.4,24.8,25.2,800000,25.1
...
```

- 必需列：`date`、`instrument`、`open`、`high`、`low`、`close`、`volume`（`vwap` 可缺省）。
- 每天对全部 `instrument` 计算一次横截面 IC，再对时间平均；`min_stocks` 控制每日最少有效标的数。
- 内部由 `single_asset/panel_data.py` 把 long 面板转成 `[T,F,N]` 张量；`CrossSectionAlphaCalculator` 逐日标准化 + 横截面相关。该 IC 与原版 Qlib `QLibStockDataCalculator` **数值完全一致**（已对比验证，差值 0.0），保证与基线和原论文的公平可比。

### 5.4 关键参数

- `target_horizon`：预测未来 N 根 K 线的收益（日线 5 ≈ 1 周，加密可更长）。目标定义为 `Ref(close, -h) / close - 1`。
- `max_backtrack_days`：计算滚动因子时额外向前取的历史天数（默认 60），避免开头出现 NaN。
- 训练 / 样本外按**时间**切分（`train_end` / `oos_start`），不能随机切分——这是时序任务的基本原则。留空时自动按 80/20 切分。

---

## 6. 五种方法：3 挖掘 + 2 基线（全部双口径）

平台共 5 种方法，**明确分两类**（基线是对照 benchmark，**不是代码继承意义上的"基类"**）：

- **挖掘方法（`category=mining`，3 种）**：RL / GP / LLM —— 自动在表达式空间搜索**新因子**，评价与入池完全一致：`SharedContext.evaluate()` → 因子池 `try_new_expr()`，差别只在「如何生成候选表达式」。
- **基线方法（`category=baseline`，2 种）**：Alpha158+LightGBM / Naive 买入持有 —— **不挖新因子**，只提供对照目标。Alpha158+LGBM 是「要超越的强基线」（经典手工因子 + 机器学习），Naive 是「买入后一直不动」的收益下限。

**全部 5 种方法均支持 `--mode single|cross` 双口径**——共用同一套表达式、因子池与 IC 函数，仅按 mode 替换数据容器与 IC 计算器。两类方法共同回答：**「自动挖出的表达式因子，能不能超过经典手工因子+机器学习（强基线）？又是否真的跑赢什么都不做的买入持有（Naive）？」** 前端 `/mining` 与 `/compare` 均按此分类渲染（挖掘/基线徽标 + 分组说明），避免把基线误当成挖掘算法。

| 类别 | 方法 | key | 核心思路 | 入口 | 单标的 | 横截面 | 适合场景 |
|---|---|---|---|---|:---:|:---:|---|
| 挖掘 | **RL（推荐）** | `single_asset_rl` | MaskablePPO 交互式一步步拼表达式，IC 作奖励，支持「换脑子」 | `single_asset.train` | ✅ | ✅ | 追求最优、可换网络结构 |
| 挖掘 | **GP（官方 gplearn）** | `gp` | 官方 `SymbolicRegressor` 符号回归：预计算时序特征→进化(pearson=IC)→表达式树翻译回 AlphaGen 入池 | `all_methods --method gp` | ✅ | ✅ | 官方实现、无需自研循环、快 |
| 挖掘 | **纯 LLM 迭代** | `llm_only` | 让大模型周期性提议/改写因子；无 API key 时用内置启发式提案器 | `all_methods --method llm` | ✅ | ✅ | 结合大模型先验 |
| 基线 | **Alpha158 + LightGBM ★** | `alpha158_lgbm` | 158 个手工因子当特征、LightGBM 回归拟合未来收益，样本外 IC 与挖掘同口径；全部超参可调 | `single_asset.alpha158_lgbm` | ✅ | ✅ | **要超越的强基线**；检验挖掘的增量价值 |
| 基线 | **Naive 买入持有 ★** | `naive` | OOS 起点买入后一直不动，不预测/不调仓；恒定信号 IC 恒为 0，用收益/夏普/回撤衡量「不折腾」下限 | `single_asset.naive_baseline` | ✅ | ✅ | **要跑赢的下限**；检验策略是否真的优于买入不动 |

> **为什么移除 DSO / HARLA / 独立 Alpha158**：DSO 官方 TF 版死绑 `tensorflow==1.14/numpy≤1.19`，官方 PyTorch 重构版仍锁 `numpy==1.19.5/numba==0.53.1` 且需 Cython 编译，在当前 Python 3.11 + numpy 2.x 均装不上，且与本项目 IC 评价/表达式体系不兼容；HARLA 与独立 Alpha158 基线价值已分别被 RL+LLM 和 Alpha158+LightGBM 覆盖。精简后 5 种方法全链路更清晰、可维护。

> **双口径说明（`--mode single|cross`，5 种方法通用）**：
> - **单标的模式**（`--mode single`，默认）：一条 OHLCV 时间序列（N=1），用 `TimeSeriesAlphaCalculator` 算时序 IC / RankIC / ICIR / Newey-West t；LightGBM 版还会给出训练集 IC（诊断过拟合）与特征重要性 Top10。
> - **横截面模式**（`--mode cross`）：long 格式面板 CSV（列 `date,instrument,open,high,low,close,volume[,vwap]`），由 `PanelData` 转成 `[T,F,N]`，用 `CrossSectionAlphaCalculator` 每天对全部标的算一次横截面 IC 再对时间平均。`min_stocks` 控制每日最少有效标的数。
> - **公平性**：两种口径共用同一目标 `close[t+h]/close[t]-1` 与同一套 IC 函数；横截面 IC 与原版 Qlib 数值一致。挖掘方法与 Alpha158+LGBM 的样本外 `oos_ic` 可直接横向比较；**Naive 是恒定信号、IC 恒为 0，只能通过收益/夏普/最大回撤对照**（不可拿 IC 比）。Alpha158 快内核仍用 pandas/numpy；Slope/Quantile/IdxMax 等缺口算子已补进 AlphaGen 表达式体系，并由 158 条预设与数值等价测试锁定（详见 10.4）。

> **GP 实现要点**：官方 gplearn 的 `fit` 强制数值输入，无法照搬原论文「字符串表达式终端」技巧（那依赖被删掉的修改版 gplearn）。本项目做法是把一组真实 AlphaGen 表达式（基础价量 + `Ref/Mean/Std/Delta` 的多窗口）预计算成数值特征列喂给官方 `SymbolicRegressor`，用官方内置 `pearson`（=IC）/ `spearman`（=RankIC）metric 驱动进化，训练完成后把表达式树翻译回 AlphaGen 前缀表达式入池。进化机制（初始化/锦标赛选择/交叉/变异/精英）100% 官方实现，代价是时序窗口在特征里预设（`feature_windows` 参数可调），不再由树动态选择。

> **实测对比（demo 随机游走数据，h=5）**：`alpha158_lgbm` 样本外 IC ≈ **0.12**（NW t≈3.5），挖掘方法在随机数据上常过拟合、样本外失效。请在你自己的真实数据上重跑以得到有意义结论——这正是强基线的价值。

- **挖掘方法共同参数**：`mode`、`min_stocks`（cross 用）、`data`、`target_horizon`、`pool_capacity`、`steps`、`train_end`、`oos_start`、`seed`、`rank_ic` 等（见 `MODE_PARAMS` + `SINGLE_ASSET_CORE`）。
- **GP 专属参数**：`population_size`、`tournament_size`、`init_depth_min/max`、`p_crossover`、`p_subtree_mutation`、`p_hoist_mutation`、`p_point_mutation`、`p_point_replace`、`parsimony_coefficient`、`feature_windows`（`steps ÷ population_size` = 进化代数）。
- **LLM 方法**：配置 `--llm_api_base` / `--llm_api_key` / `--llm_model` 走真实 OpenAI 兼容接口，调用使用 **OpenAI 官方 SDK**（`openai==3.68.0` 的 `OpenAI()` client，自带超时/重试/结构化错误；`base_url` 自动兼容带 `/chat/completions` 或 `/v1` 的写法）；key 通过环境变量 `AG_LLM_API_KEY` 安全注入。不配置则用内置启发式提案器，无需外网；API 调用失败也会自动回退启发式。
- **所有方法的全部参数**都可在 Web 看板「因子挖掘」页设置，由 `web/api/catalog.py` 结构化描述、后端动态生成命令行；前端按 `category` 把方法分成「挖掘 / 基线」两组并给出分类说明。
- **基线方法参数**：Alpha158+LGBM 的 `mode/data/target_horizon/...` 与 GBDT 超参全部前端可调；Naive 只需 `mode/data/target_horizon/train_end/oos_start/save_dir`，无模型超参。

---

## 7. 强化学习「换脑子」

RL 方法支持替换 PPO 的**特征提取网络**（俗称「换脑子」），三种结构共用同一套动作屏蔽、因子池和 PPO 逻辑，只换网络结构：

| policy | 结构 | 特点 | 可调参数 |
|---|---|---|---|
| `lstm`（默认） | LSTM 循环网络 | 参数少、训练快，内置时序归纳偏置 | `n_layers`、`d_model`、`dropout` |
| `transformer` | Transformer 编码器 | 自注意力捕捉长程依赖；**已做 padding 裁剪 + masked 池化专项提速** | `n_layers`、`d_model`、`n_head`、`d_ffn`、`dropout`、`pool_mode` |
| `decoder` | Transformer 解码器式编码器 | 另一种注意力结构，可对比实验；**同样享受裁剪 + masked 提速** | 同上 |

### Transformer 专项提速（与 LSTM 优化路径不同）

注意力网络此前有两个**特有**瓶颈，LSTM 优化未覆盖：

1. **padding 未裁剪**：旧实现对满 16 个 token 做 O(seq²) 自注意力，而 RL 早期表达式常仅 1~3 个 token，绝大多数是无效 padding。现裁剪到 batch 内真实最长序列，**已证明不改变任何有效 token 的输出（误差 < 1e-6）**。
2. **mean 池化污染**：旧 `res.mean(dim=1)` 把 padding 位置的非零表示算入池化，稀释真实信号（实测 masked 与旧 mean 差异达 1.3）。新增 `pool_mode`：
   - `masked`（默认）：只对非 padding 位置求平均，修复正确性缺陷并配合裁剪提速；
   - `mean`：保留旧行为供 A/B 对比。

实测前向耗时（CPU，240 步真实训练链路已验证跑通）：

| batch | 表达式长度 | 优化前 | 优化后 | 提速 |
|---|---|---|---|---|
| 128 | 2 | 10.68 ms | 2.49 ms | **4.30×** |
| 128 | 5 | 12.13 ms | 5.95 ms | **2.04×** |
| 32 | 2 | 2.43 ms | 1.10 ms | **2.21×** |

> batch=1（rollout 单条前向）受 Python 调度主导基本持平；满长度（16 token）masked 模式约 5% 开销，是正确性修复的合理代价。表达式随挖掘推进会变长，故早期训练收益最明显。

```bash
PYTHONPATH=. python -m single_asset.train --data <数据.csv> \
    --policy transformer --d_model 128 --n_head 4 --d_ffn 256 \
    --pool_mode masked --steps 100000
```

> 约束：选 `transformer` / `decoder` 时，`d_model` 必须能被 `n_head` 整除（多头注意力要求），否则会直接报错提示。
> 实现：`alphagen/rl/policy.py` 的 `build_features_extractor()` 工厂 + `POLICY_NETWORKS` 注册表 + `_pool_valid()` 池化。
> 单测：`tests/test_rl_transformer_perf.py`（裁剪等价性 + masked 正确性 + 工厂装配 + 边界）守护"优化不牺牲正确性"。

---

## 8. Web 看板 AlphaGen Studio

### 8.1 技术栈

- **后端**：FastAPI + Uvicorn + Pydantic，把所有后端能力暴露为 REST API
- **前端**：React 19 + Vite 8 + TypeScript 7 + Tailwind 4 + shadcn/ui + shadcn-dashboard-01 风格 + Recharts 图表
- **架构**：前后端分离；生产构建后 FastAPI 直接托管前端静态资源，并做 SPA fallback（子路由刷新不 404）

### 8.2 八个页面（按「架构闭环」顺序组织侧边栏）

| 顺序 | 页面 | 路由 | 功能 |
|---|---|---|---|
| ① | 数据管理 | `/data` | 上传 / 生成 / **同花顺 fuyao 拉取真实 K 线** / 预览 OHLCV（CSV/Parquet）；导入即校验能否挖掘，单标的/横截面双口径体检报告 |
| ② | 全局配置 | `/settings` | 设置算子、时间窗、常数、奖励等全局参数与依赖状态 |
| ③ | 因子挖掘 | `/mining` | 按「挖掘方法 / 基线方法」两组选择 5 种方法之一（挖掘：RL / 官方 gplearn GP / LLM；基线：Alpha158+LightGBM / Naive 买入持有），带分类说明与徽标、配置全部超参、启动/停止训练、看实时进度日志 |
| ④ | 因子池 | `/pool` | 查看挖掘产出的因子、权重、IC 表现 |
| ⑤ | 表达式实验室 | `/expression` | 手写/载入表达式、语法校验、实时 IC/ICIR/IC 曲线分析 |
| ⑥ | 策略回测 | `/backtest` | 用因子跑择时回测，看净值曲线与夏普/回撤等指标 |
| ⑦ | 方法对比 | `/compare` | 5 种方法（3 挖掘 + 2 基线）的类别、特性、单标的/横截面矩阵、参考 IC 与「LGBM 基线」参考线横向对比；Naive 行标注为恒定信号、不画 IC |
| — | 总览 | `/` | 全局状态、依赖版本、GPU、近期任务 |

### 8.3 主要 API

| 分组 | 端点 | 说明 |
|---|---|---|
| 系统 | `/api/health`、`/api/catalog`、`/api/system/status` | 健康检查、能力目录、依赖/GPU 状态 |
| 配置 | `/api/config`、`/api/config/reset` | 读取 / 保存 / 重置全局配置 |
| 表达式 | `/api/expression/parse`、`/api/expression/evaluate` | 解析、求时序 IC/ICIR/IC 序列 |
| 数据 | `/api/data/list`、`/api/data/upload`、`/api/data/generate`、`/api/data/preview`、`/api/data/validate` | 数据管理；`upload` 不合格返回 400+报告，`validate` 对已有数据体检（`mode=auto\|single\|cross`） |
| 同花顺 fuyao | `/api/data/fuyao/search`、`/api/data/fuyao/fetch` | 标的检索（POST body，名称→thscode）/ 历史 K 线拉取（落盘+双口径校验）；q 与 Key 均由前端本次传入，Key 只进请求头/请求体、不进 URL、不读环境变量、不落盘 |
| 训练 | `/api/train/start`、`/api/train/list`、`/api/train/status/{id}`、`/api/train/stop/{id}`、`/api/train/log/{id}` | 异步子进程训练 + 结构化进度日志（含 `log_entries` 级别/时间戳/阶段/耗时）+ `dry_run` 查看命令 + 一键下载完整 `.log` |
| 因子池 | `/api/pool/list`、`/api/pool/detail` | 因子池列表与明细 |
| 回测 | `/api/backtest/run` | 单标的择时回测；返回中附 `logs`（各阶段耗时）与 `trace`（信号/仓位/成本/指标中间量快照） |
| 对比 | `/api/methods/compare` | 方法对比 |

> 设计要点：训练任务在**独立子进程**中运行，后端用线程实时读日志、解析进度；子进程用 `MiningLogger` 打结构化里程碑（`[时间戳] [级别] [阶段] 消息 (+耗时ms)`），后端解析为 `log_entries` 供前端按级别着色；失败时从日志尾部提取真正的异常行，而不是无用的「exit code」。回测不再是黑盒——`StageTracer` 记录加载/求值/映射/成本/指标各阶段耗时，`trace` 给出可 JSON 化的中间量诊断。前端的全部表单项由 `catalog.py` 驱动，后端新增参数会自动出现在前端。

---

## 9. 配置体系与参数生效链路

这是「前端设置真实生效」的核心机制，分两层：

### 9.1 全局配置（Settings 页）

```
前端 Settings 保存
   → web/api/config_store.py 写入 runtime_config.json
   → apply_to_env() 注入 AG_* 环境变量（主进程 + 训练子进程）
   → alphagen/config.py 读取 AG_* 常量（算子、时间窗、常数、奖励、最大长度等）
   → 训练子进程真正使用新配置
```

可配置项（`config_store.SCHEMA`）：`MAX_EXPR_LENGTH`、`MAX_EPISODE_LENGTH`、`DELTA_TIMES`、`CONSTANTS`、`REWARD_PER_STEP`、`OPERATORS`。未设置环境变量时退化为原论文默认值，保证向后兼容。

### 9.2 方法参数（Mining 页）

`catalog.py` 把每个方法的所有参数结构化描述（key / 类型 / 默认值 / 范围 / 说明），前端据此动态渲染表单；后端 `main.py` 的 `_build_command()` 把表单值转成命令行参数（API key 等关键信息走环境变量，不进命令行明文）。

> 结论：**后端暴露的每一个可调参数，前端都能设置，且都真实生效**。这是经过三层审计保证的：① 每个训练方法的「`catalog.py` 暴露 → `_build_command` 传参 → CLI/函数签名接收」三方拉平对比，零遗漏、零死参数；② 反向核对后端 CLI 定义的参数全集均被前端覆盖（唯一例外是 `train.py` 的 `csv` 向后兼容别名，无需单独暴露）；③ 非训练端点同步核对——回测页只保留 `/api/backtest/run` 真实消费的 4 个参数（`open_cost/close_cost/z_clip/ann`），不暴露任何无对应后端的假控件；表达式实验室补齐了 `train_end`（评价截止日）控件。

---

## 10. 回测

1. **Web 看板 / 单标的择时**（`web/api/main.py` 的 `/api/backtest/run`）：信号 = 表达式值 → z-score 截断 → tanh 映射成 [-1,1] 仓位 → 扣双边手续费 → 输出净值曲线、夏普、年化收益、最大回撤、胜率。适合单标的快速验证。

> 注：原实验性 Qlib 多股票回测（`backtest.py` + `alphagen/trade/`）依赖本地全市场 Qlib 二进制数据与冒牌 qlib 包，已在源码精简中彻底删除，不再提供。

### 10.1 算子 / 特征扩展与日志可观测性

本轮在系统各扩展点上做了两组增强，全部守项目铁律（测试 + 前端覆盖 + 文档同步 + 参数前端真相源）。

**（一）算子：44 个全部默认启用**

- 启用此前已实现但未默认启用的 6 个：`Sign / Pow / Skew / Kurt / Rank / CSRank`。
- 新增 8 个（均带数值安全兜底，近零/负数不产生 NaN/inf）：
  - 一元 `Sqrt`（对绝对值开方）、`Inverse`（倒数，近零置 0）、`Sin` / `Cos`（周期性，弧度输入）；
  - 二元 `Mod`（取模，rhs 近零置 0）；
  - 滚动 `ArgMax` / `ArgMin`（窗口内极值位置，刻画「距最高/最低点天数」）；
  - 双序列 `Beta`（CAPM `Cov/Var`，Var 近零置 0）。
- Alpha158 缺口再补 8 个**单输入滚动算子**（全部沿用 `RollingOperator(expr, window)`，不动 parser 类别）：`Slope`（价格对时间轴回归斜率，Alpha158 `BETA`）、`Rsquare`（时间回归 R²）、`Resi`（末日回归残差）、`Quantile20/Quantile80`（线性插值分位，对应 `QTLD/QTLU`）、`TSRank`（当前值窗口内分位，修正旧 `Rank` 方向相反的问题）、`IdxMax/IdxMin`（距极值天数 0..N-1，配 `/N` 得 Aroon 的 `IMAX/IMIN`）。
- 三处真相源逐项一致：`expression.Operators`、`config._DEFAULT_OPERATORS`/`OPERATORS`、`config_store.OPERATORS` 默认、`catalog.OPERATORS`（前端 Settings 的启用集合）。新算子可直接在表达式实验室/回测中用前缀表达式书写，如 `ArgMax($close,20)`、`Beta($close,$volume,20)`、`TSRank($close,20)`。

**（二）特征字段：11 个通道（OHLCV+VWAP + 4 派生字段 + `$tr`）**

- 新增 `$amount`（成交额 close×volume）、`$return`（日收益率 pct_change）、`$turnover_rate`（换手率，缺列时用 volume/MA(volume,20) 量比代理）、`$adj_close`（复权价，缺列回退 close）。
- `$tr`（真实波幅）：无窗口的**点级派生**量 `max(H−L, |H−C₋₁|, |L−C₋₁|)`，首行退化为 H−L；横截面按 instrument 分组、日期排序后计算，绝不跨标的串前收。**ATR 未做成固定窗口特征，也未做成三元算子**——而是 `$tr` 特征 + 现有滚动算子 `Mean/Ema($tr,N)` 自由组合（详见 10.3）。
- **全部可由 OHLCV 派生**：只有 5 个 OHLCV 列的老数据照样能挖，不会因为缺列报错；CSV 提供了真实列（含 `amount/amt`、`turnrate`、`adjclose`、`tr/true_range` 等别名）则优先用真实值。
- `FeatureType` 0..5 数值保持原样向后兼容，6..9 为派生字段，10 为 `$tr`；数据张量通道从 6 扩到 11，parser/`Feature.evaluate`/RL 动作空间均已同步（`SIZE_FEATURE = len(FeatureType)` 自动适配）。

**（三）日志可观测性：回测轨迹 + 前端增强 + 挖掘结构化**

| 能力 | 后端 | 前端 |
|---|---|---|
| 回测轨迹 | `/api/backtest/run` 返回 `logs`（各阶段耗时）+ `trace`（信号/仓位/换手/成本/指标快照），由 `web/api/runlog.py` 的 `StageTracer` 打点 | 回测页「执行轨迹与诊断」卡片展示阶段耗时与中间量，回测不再是黑盒 |
| 挖掘结构化 | 子进程 `MiningLogger` 输出 `[时间戳] [级别] [阶段] 消息 (+耗时ms)`；`_run_task` 解析成 `log_entries`（INFO/OK/WARN/ERROR/RAW） | 挖掘页按级别着色、显示全量可滚动、自动滚到底部，关键里程碑（每轮 OOS IC/池大小）打点可见 |
| 日志下载 | `GET /api/train/log/{id}` 返回完整 `.log`（含路径遍历防护） | 挖掘页「下载完整日志」按钮，浏览器保存 `.log` 文件 |

### 10.2 同花顺 fuyao 真实行情接入

除几何布朗运动合成数据外，「数据管理」页可直接拉取**同花顺金融数据服务（fuyao / hithink-finance）**的真实 A 股历史 K 线，走与上传完全相同的导入校验链路。适配层在 `web/api/fuyao.py`，四个设计要点：

- **零新增依赖**：用 Python 标准库 `urllib` 访问 REST，不引入 `requests`。所有 HTTP 收敛到单一 `_http_get`，测试注入 mock 永不真连外网。
- **参数前端真相源（第四铁律）**：q、标的、日期、周期、复权、Key 等**全部由前端本次传入**；后端**零环境变量读取**（适配层不含 `os.environ` / 任何 Key 变量名，由 `test_no_env_var_reference_in_source` 源码级守护），也不提供隐藏默认值兜底——缺 Key 直接 422/400。
- **Key 安全**：API Key 由前端 `sensitive` 输入框**本次传入**，只进请求头 / POST 请求体、不进 URL、不写日志、不落盘、不回显、不回退环境变量。配置状态与掩码由**前端本地判断**（不向后端查询「是否已配置」，已删除原 `/status` 端点）。
- **字段映射**：`date_ms`（按 Asia/Shanghai 转 `yyyy-MM-dd`）、`open/high/low/close_price`、`volume`、`turnover→amount`（真实成交额，喂给新增的 `$amount` 特征）、`vwap = turnover/volume`（真实成交额加权均价，缺失退化为典型价）；停牌空值行自动丢弃。
- **双口径校验**：拉取结果经 `_validate_uploaded` 体检后才落 `data_uploads/`，不合格当场报错，`filename` 路径穿越被净化。

| API | 说明 |
|---|---|
| `POST /api/data/fuyao/search` | 标的检索：POST body 传 `q`/`api_key`/`limit`，名称 / ticker / thscode → 规范化候选（供前端下拉选 `thscode`）；Key 不进 URL |
| `POST /api/data/fuyao/fetch` | 拉历史 K 线 → 标准 OHLCV（含 `amount`/`vwap`）→ 双口径校验 → 落盘；`api_key` 前端必填；支持 `csv`/`parquet`、`forward`/`backward`/`none` 复权、`1d`/`1w`/`1mo` 周期 |

**用法**：到 <https://fuyao.aicubes.cn/admin/> 签发 API Key → 数据管理页「同花顺 fuyao 获取 OHLCV」卡片里填入 API Key（仅本次使用）、检索标的、选周期与复权、点「拉取并保存」。无需在服务端配置任何环境变量。单只历史 K 线窗口最长 10 年；批量/全市场场景仍建议用 fuyao 官方 `marketdb` 本地库，本接入面向单标的挖掘取数。

### 10.3 ATR 的架构决策：拆成「点级特征 + 滚动算子」

ATR（Average True Range）天然横跨「特征」与「算子」两层：真实波幅 TR 是**无窗口的点级派生量**（只依赖当根与前一根 OHLC），而 ATR 是 TR 的 **N 日平滑**（带窗口）。据此选择「拆分」而非任一单一形态：

| 方案 | 窗口可调 | RL/GP 易挖 | 改动面 | 结论 |
|---|---|---|---|---|
| **拆分：`$tr` 特征 + `Mean/Ema($tr,N)`**（采用） | ✅ 前端/表达式自由指定 N | ✅ `$tr` 是叶子、可组合 ATR 排名/变化率/波动调整动量等一族因子 | 小（+1 通道） | ✅ 最干净、守第四铁律 |
| 纯表达式模板（现有算子直接拼 TR） | ✅ | ❌ 表达式树过深，RL 难自动挖出 | 零 | 仅适合手动/基线 |
| 纯特征 `$atr`（预计算固定 14 日列） | ❌ 窗口焊死 | ✅ | 中 | 不采用 |
| 纯算子 `ATR`（三元输入 H/L/C + 窗口） | ✅ | ✅ | 大（需新增三元滚动算子类别，动 parser/类型栈/action space） | 不采用 |

- 表达式实验室一键模板已加 `ATR-14` = `Mean($tr,14)`、`ATR-EMA-14` = `Ema($tr,14)`、`波动率调整动量` = `Div(Sub($close,Ref($close,20)),Mean($tr,20))`，全部由 `catalog.expression_presets` 驱动、前端自动渲染。
- 说明：严格 Wilder ATR 用 RMA（α=1/N 递归），本项目 `Ema` 为 α=2/(N+1) 的有限窗口加权；用 `Mean/Ema(TR,N)` 近似 ATR 是因子挖掘的通行做法，属框架固有取舍，不影响可用性。

### 10.4 Alpha158 全因子入库决策：算子 + 预设，而非新特征

Alpha158 的 158 个因子要「每一个都能被表达式实验室 / RL / GP / LLM / 回测直接载入」。决策不是把 158 个因子做成特征，也不是做成 158 个原子算子，而是**拆成三层**：

| 层 | 内容 | 理由 |
|---|---|---|
| **点级特征（Feature）** | 仍只有 11 个通道（OHLCV+VWAP+`$amount/$return/$turnover_rate/$adj_close/$tr`） | 窗口焊死在列里会违反第四铁律；`FeatureType` 从 11 膨胀到 169 会污染 action space |
| **缺失原子算子（Operator）** | 只补 8 个：`Slope/Rsquare/Resi/Quantile20/Quantile80/TSRank/IdxMax/IdxMin` | 其余因子用现有 44 个算子即可精确拼出；不新增三元/四元类别，parser/类型栈零改动 |
| **表达式预设（Preset）** | `alpha158_expressions()` 从官方模板派生 158 条可解析公式，注入 `catalog.expression_presets` | 前端零硬编码、自动渲染；每个因子都能一键载入做复评/回测/种子 |

`KBAR`/`PRICE`/`ROLLING` 官方公式常量**保持原样**作为数值真相源；新增的 `*_ALPHAGEN_FORMULAS` 只是同一公式的前缀写法（把 infix `+,-,>` 改成 `Add/Sub/Greater`，把 `Slope/Quantile/IdxMax` 映射到新算子）。`tests/test_alpha158_expressions.py` 对 158 个因子逐一断言：表达式可解析、求值结果与 pandas 内核 `compute_alpha158()` **数值与 NaN 掩码完全一致**、`catalog` 预设齐全、`FeatureType` 未扩通道。

配套细节：
- `catalog.CONSTANTS` / `config.CONSTANTS` 新增 `0.0` 与 `1e-12`（Qlib `QIBL_EPS`），parser 同步支持科学计数法，保证 `+1e-12`、`Greater(...,0)` 能在表达式中精确书写。
- `IdxMax/IdxMin` 返回**距极值的天数**（0..N-1，与 Qlib 一致），Aroon 由 `IdxMax/N` 得到；旧 `Rank` 方向与 Qlib 相反，Alpha158 统一用 `TSRank`。
- 强基线 LGBM **仍走 pandas/numpy 快内核**，不改成表达式逐条求值；表达式版本负责可发现性、可组合性与一致性契约。

### 10.5 方法分类与 Naive 买入持有基线

**问题**：此前 4 种算法并列展示，容易把 Alpha158+LightGBM 误当成「第四种挖掘算法」。它其实不产出新因子表达式，只是对照用的强基线。

**决策（前后端统一，均为前端真相源）**：

- `catalog.METHODS` 每个方法带 `category`：`mining`（RL / GP / LLM）或 `baseline`（Alpha158+LGBM / Naive）。
- 前端 `/mining` 按 `category` 把 Tabs 分成「挖掘方法 / 基线方法」两组，组头写明「自动产出新因子表达式」与「固定或朴素对照，不产生新因子」；选中项徽标写明「挖掘 · 产出新表达式」或「基线 · 不挖新因子」。页面标题由「选择挖掘方法」改为「选择方法」。
- 前端 `/compare` 增加「类别」列与基线徽标；Naive 的 IC 单元格显示「— (恒定信号)」而非 0，避免误读。
- `/api/methods/compare` 的 `note` 与 `items` 同步标注 `category` / `is_baseline`；`tests/test_coverage_contract.py` 断言对比页同时覆盖两类且 Naive 为基线。

**Naive 买入持有基线**（`single_asset/naive_baseline.py`）：

- **语义**：`single` = 样本外首根收盘价买入并持有到最后一根；`cross` = 首个 OOS 交易日等权买入全部标的后不再调仓（组合净值 = 各标的 `P_t / P_买入` 的等权平均，权重自然漂移，**非每日再平衡**）。
- **时间隔离**：复用 `alpha158_lgbm._split_positions`，与挖掘方法同口径、样本外前留出 `target_horizon` 天 gap。
- **评价指标**：恒定信号 ⇒ **IC 恒为 0**，不能拿 IC 与挖掘方法比；输出 `total_return / annual_return / annual_vol / sharpe / max_drawdown` 与下采样净值序列，落盘 `naive_single.json` / `naive_cross.json`。
- **结果可见**：`/api/pool/list` 收录 `naive_*.json` 并标为 `baseline`，展示用 `annual_return`（不是 `best_ic`），避免把收益当成 IC。
- **参数全前端传入**：`mode/data/target_horizon/train_end/oos_start/save_dir`，无后端隐藏默认值、无环境变量读取。

**公平性提醒**：Naive 是「不折腾」的收益下限，不是强基线。只有策略的样本外收益/夏普稳定跑赢 Naive，且 IC 跑赢 Alpha158+LGBM，才算挖掘方法真正有效。

### 10.6 全链路表达歧义审计

在 10.5 完成「方法分类」后，对前端 8 个页面、后端 catalog 与全部 API 响应文案做了一轮系统性的「表达歧义审计」，修复以下会误导判断的问题（不再只是措辞，部分是真实数据口径错误）：

| 类别 | 位置 | 修复前 | 修复后 |
|---|---|---|---|
| 数据口径 | `/` KPI「最佳组合 IC」 | 对因子池、LGBM（`oos_ic`）、Naive（年化收益）三种口径取 `max` 并统一标成 IC | 只取 `kind=pool`（及示例池）的 `best_ic`，标题改「最佳因子池 IC」并标注「仅挖掘池」 |
| 数据口径 | `/api/pool/detail` | Naive 产物无 `exprs`/`top_features`，归为 `unknown`、`best_ic=None`、明细空白 | 新增 naive 分支，用累计/年化收益、夏普、最大回撤作明细行，`best_ic=None`、`metric_label=年化收益`、`note` 说明恒定信号 |
| 自相矛盾 | `/backtest` 配置卡 | 标题写「映射自 QlibBacktest / TopkDropoutStrategy」，页尾却说这是需要 Qlib 的多股票策略 | 统一为「单标的择时简化回测：信号→仓位(tanh)→净值」，并点明基准净值即 Naive 基线 |
| 过时计数 | `/`、`/settings`、顶栏徽标 | 仍称「4 算法 / 四种挖掘方法」 | 统一为「3 挖掘 + 2 基线」 |
| 图表误导 | `/compare`、`/` RankIC 图 | Naive 的 `ic=0` 画成柱，参考线 `y=0.12` 硬编码 | 两图过滤 Naive（恒定信号无 IC），参考线从数据读取并标注「示意」，副标题注明「示意参考值，非实测」 |
| 基线明细 | `/pool` 明细表 | 表头固定「表达式/权重/IC」，LGBM 行填的是特征名+重要性 | 按 `kind/method` 动态表头：基线显示「特征/权重」、Naive 显示「指标/数值」，并展示 `note` |
| 失效提示 | `/expression` 算子页 | 提示「灰色算子未启用」——实际 44 个算子全启用、无灰色 | 改为「44 个算子全部默认启用，颜色仅区分算子类别」 |
| 假数据 | `/` KPI | `delta=12.5 较上周`、`delta=4.2 样本外`、数据集恒为 `1` | 移除假环比，数据集改为 `api.dataList()` 真实数量 |
| 配色 | `/` KPI 涨跌 | 正增长绿、负红（美股习惯） | 改为 A 股习惯：涨红跌绿 |

后端注释中「4 种挖掘方法（含 Alpha158+LGBM）」「两个 RL 方法共用」也一并改为准确口径（3 挖掘 + 2 基线；单一 RL 方法的多种「换脑子」网络）。守护测试：`test_pool_baseline_visibility.py` 新增 Naive 列表口径与详情非空白两项；前端 `api.test.ts` 新增 compare 的 Naive 基线标记契约。

### 10.7 收益/回撤指标落盘与三页对比

**问题**：审计后仍有缺口——除 Naive 外，各方法训练产物只有 IC，没有总收益率与最大回撤，导致方法对比维度单一，Naive「收益下限」的意义无法体现。

**数据层（真实落盘）**：新增 `single_asset/trade_metrics.py`，把回测页那套「信号→z-score→tanh 仓位→扣成本→净值→指标」抽成纯函数 `signal_to_metrics()`，并提供 `pool_backtest_metrics(pool, calc_test)` 用样本外组合信号算真实指标。口径与回测页严格一致。各训练入口落盘时注入 `trade_metrics`：

| 方法 | 信号来源 | 落盘位置 |
|---|---|---|
| RL / GP / LLM | 因子池在样本外的组合信号 `make_ensemble_alpha` | `*_pool.json` 的 `trade_metrics` 字段 |
| Alpha158+LGBM（single + cross） | 样本外预测 `pred_oos`，收益 `y_oos` | `alpha158_lgbm_*.json` 的 `trade_metrics`（cross 模式同口径拍平计算） |
| Naive | 恒定信号买入持有 | 结果 JSON 顶层（已有 total/annual/sharpe/max_drawdown） |

旧产物无该字段时前端显示「—」，**不编造数值**。交易口径沿用回测页默认（`z_clip=3`、开平各 `0.0015`、`ann=252`），不引入后端隐藏默认值。cross 口径为一致性优先的简化（拍平成长序列套同一公式），用于横向对比而非精确交易复盘，`trade_metrics.py` 文档已如实说明。

**展示层（三页）**：
- `/compare`：新增「总收益率/最大回撤」对比图与表格两列（涨红跌绿）；note 明示 IC/收益/回撤均为示意参考值，真实值在因子池页。
- `/pool`：列表项显示收益/回撤；详情新增「样本外总收益率」「最大回撤」指标卡，读 `trade_metrics` 真实落盘值。
- `/`：总览新增「最佳池总收益率」「最佳池最大回撤」KPI，取 IC 最高池的真实值。

守护测试：`tests/test_trade_metrics.py` 9 项（纯函数口径/边界/成本单调性 + 真实 SharedContext 集成 + GP 落盘含字段 + **LGBM single/cross 落盘均含 trade_metrics**）；`test_pool_baseline_visibility.py` 增列表/详情指标透传与 compare 三项指标齐全；前端 `api.test.ts` 增 compare 与 poolDetail 字段契约。

**收尾复审补丁**（本轮）：以当前代码为准复查发现两处遗留并修复——① `alpha158_lgbm` 的 **cross 模式此前未落盘** `trade_metrics`（只有 single 有），现已用同口径补齐，横截面 LGBM 产物在因子池页也能显示真实收益/回撤；② 回测页年化/累计收益卡此前仍是"正绿负红"，与全站 A 股"涨红跌绿"相反。为此在前端抽出 `lib/utils.ts` 的 `pnlColorClass/pnlColorHex` 作为**涨红跌绿单一真相源**，Overview/Backtest/Compare/Pool 四处收益/权重着色统一调用，并以 `utils.test.ts` 3 项守护，杜绝各页面再次漂移。

---

## 11. 源码精简与第三方依赖清理

原论文仓库含大量横截面实验遗留：`gplearn/`、`dso/` 等第三方源码拷贝，以及 Qlib 数据层、旧 LLM 客户端、数据采集脚本等。本项目分批彻底精简，仓库只保留 4 算法主链路所需代码：

- **删除源码拷贝**：仓库内不再保留 `gplearn/`、`dso/` 目录。
- **GP 改用官方实现**：主链路 GP 使用 PyPI 官方 `gplearn==0.4.3`（`single_asset/gp_gplearn.py`），彻底放弃原自研 GP 循环。
- **DSO / HARLA / 独立 Alpha158 移除**：DSO 官方版死绑旧版 TF/numpy 与当前环境不兼容；HARLA 价值由 RL+LLM 覆盖；独立 Alpha158 由更强的 Alpha158+LightGBM 覆盖。平台提供 5 种方法：3 种挖掘（RL / GP / LLM）+ 2 种基线（Alpha158+LightGBM / Naive 买入持有）。
- **彻底清理僵尸子系统**（源码精简）：删除与主链路完全断开的 `alphagen_qlib/`（冒牌 qlib 数据层）、`alphagen_llm/`（旧 LLM 客户端，已被官方 openai SDK 取代）、`alphagen_generic/`（自研算子/特征库）、`alphagen/trade/`、`scripts/`、`data_collection/`、`research/`、`backtest.py`、`trade_decision.py`。`FeatureType` 与 `StockData` 协议已提取到 `alphagen/data/feature_type.py`（零 qlib 依赖、零 pandas 加载逻辑）。
- **清理运行时残留**：删除 `out/`、`data_uploads/`、`__pycache__` 等产物目录与旧检查报告；`.gitignore` 补充忽略规则。
- 相关排查过程见 `docs/AlphaGen第三方源码入库排查报告.html`、`docs/AlphaGen自研代码第三方库替代排查报告.html`。

> 精简后仓库只保留：核心库 `alphagen/`、挖掘核心 `single_asset/`、Web 看板 `web/`、测试 `tests/`、文档 `docs/`、图片 `images/`。所有僵尸代码均可从 git 历史找回。

---

## 12. 依赖说明

- 全部 Python 依赖更新至 Python 3.11 下可用的最新版，并在源码精简后删除了仅僵尸脚本需要的 `baostock`/`gym`/`shimmy`/`matplotlib`/`num2words`/`requests`/`tqdm` 等显式声明，详见 `requirements.txt`。
- 核心 RL 使用官方 `gymnasium`（旧的 `gym` 已随实验脚本一并移除）。
- `gplearn==0.4.3`：GP 主链路的官方符号回归实现，官方最新版已支持 Python 3.11。
- `openai==3.68.0`：LLM 主链路的官方 SDK（`OpenAI()` client），替代原手写 urllib；兼容任意 OpenAI-compatible 端点。
- `numpy==2.4.6`：因绝对最新版 2.5.5 要求 Python ≥ 3.12，故锁定 3.11 可用最高版。
- `lightgbm==4.7.0`：Alpha158 + LightGBM 强基线所需（`python -m pip install lightgbm`）；自带 scipy / narwhals 依赖。
- `scipy==1.17.1`：IC / RankIC 的**官方统计基准库**——并列平均秩的语义以 `scipy.stats.rankdata(method="average")` 为准；主链路已改为纯 torch 向量化实现（见第 17 节性能优化），scipy 保留在单测中做逐元素交叉验证；Pearson 为向量化公式，与 `scipy.stats.pearsonr` 等价。
- `pandera==0.26.0`：数据导入校验的**官方 schema 库**——`single_asset/validate.py` 用 `pandera.DataFrameSchema`（`coerce` + `Check.gt/ge` + `isfinite`）拦截非数值/inf/非法价格，业务诊断（OHLC 逻辑、行数、面板覆盖率、口径推荐）仍是 pandas。
- **Qlib 依赖已彻底移除**：此前 `qlib==0.0.2.dev20` 实为冒牌包（来自 Q-Engineering，非微软官方），且仅实验性横截面脚本引用。这些脚本连同 `alphagen_qlib/` 数据层已在源码精简中全部删除，主链路 4 算法 + Web 完全不依赖任何 qlib 包。Alpha158 公式定义已作为官方常量保留在 `alpha158_official.py`，计算用 pandas 适配 CSV/Parquet 数据栈。
- **「尽可能换官方库」落地清单**（保留领域核心自研，其余尽量用官方实现）：

  | 模块 | 实现 | 性质 |
  |---|---|---|
  | RL / 动作掩码 | `sb3_contrib.MaskablePPO` + `gymnasium` | 官方 |
  | 策略网络底座 | PyTorch `nn.LSTM/TransformerEncoder` + SB3 `BaseFeaturesExtractor`；位置编码为 PyTorch 官方教程正弦公式 | 官方扩展点 |
  | 因子池权重求解 | 凸目标（L1 正则二次型）用坐标下降精确求解 + `np.linalg.lstsq`；ICIR 目标用 `torch.optim.Adam` | 官方数值方法 |
  | GP | `gplearn.SymbolicRegressor` | 官方 |
  | LLM | `openai` SDK | 官方 |
  | IC / RankIC 秩次 | 语义对齐 `scipy.stats.rankdata`，主链路为纯 torch 向量化实现 | 官方语义 |
  | 数据校验 schema | `pandera.DataFrameSchema` | 官方 |
  | Alpha158 公式定义 | `alpha158_official.py`（微软官方 `Alpha158DL` 公式常量，158 因子单一真相源 + 自检） | 官方公式 + pandas 计算适配 |
  | **保留自研（官方无对应）** | 表达式 DSL（`expression/tree/tokens`）、RL 表达式环境、`action_masks`、因子池结构、LLM 提示词、Alpha158 的 CSV/Parquet 双口径计算引擎、parser | 领域核心 |
- 前端依赖版本见 `web/frontend/package.json`，均为各包最新稳定版；构建脚本白名单在 `pnpm-workspace.yaml` 配置。
- **测试依赖**：后端 `pytest==9.2.0` + `httpx==0.28.1`（FastAPI TestClient）；前端 `vitest` + `jsdom` + `@testing-library/react`（均为 devDependencies）。

---

## 13. 文档导航

`docs/` 目录下提供了全套中文 HTML 文档，按阅读顺序：

| 文档 | 用途 |
|---|---|
| `AlphaGen项目分析.html` | 原项目大白话分析 + 流程图（入门） |
| `AlphaGen单标的改造指南.html` | 从横截面到单标的设计与改动 |
| `AlphaGen新手完全指南.html` | ★ 零基础教学：手绘全链路流程图 + 代码级逐层讲解 |
| `AlphaGen前后端功能覆盖审查.html` | 前后端功能对齐审计 |
| `AlphaGen全参数前端可配置改造.html` | 全参数可配置改造说明 |
| `AlphaGen全方法单标的支持改造.html` | 五种方法支持单标的说明 |
| `AlphaGen依赖全量升级报告.html` | 依赖升级明细 |
| `AlphaGen第三方源码入库排查报告.html` / `AlphaGen第三方依赖盘点与精简建议.html` / `AlphaGen自研代码第三方库替代排查报告.html` | 源码清理与精简相关 |
| `AlphaGen持续迭代审计报告.html` | 8 轮持续迭代批次的问题与修复记录 |

另有工作区根目录的三份历史分析文档（`AlphaGen项目分析.html`、`AlphaGen单标的改造指南.html`、`AlphaGen前后端功能覆盖审查.html`），内容与 `docs/` 中对应文档一致。

---

## 14. 引用与致谢

```bibtex
@inproceedings{alphagen,
    author = {Yu, Shuo and Xue, Hongyan and Ao, Xiang and Pan, Feiyang and He, Jia and Tu, Dandan and He, Qing},
    title = {Generating Synergistic Formulaic Alpha Collections via Reinforcement Learning},
    year = {2023},
    doi = {10.1145/3580305.3599831},
    booktitle = {Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining},
}
```

```bibtex
@article{HARLA,
  author = {Yu, Shuo and Xue, Hongyan and Ao, Xiang and He, Qing},
  title = {A hybrid approach to formulaic alpha discovery with large language model assistance},
  journal = {Frontiers of Computer Science},
  volume = {20}, number = {2}, pages = {2002316}, year = {2026},
  doi = {10.1007/S11704-025-41061-5},
}
```

原项目由 MLDM 研究组（中科院计算所 IIP）维护，维护者：Hongyan Xue、Shuo Yu。感谢所有上游贡献者与研究者。

---

## 15. 维护约定

> **本 README 是项目的唯一权威总入口，必须与代码保持同步。**

自本版起，确立以下约定并长期执行：

1. **调整即同步**：每次对项目做任何调整——包括但不限于新增/删除文件、修改函数签名、增减参数、变更 API、升级依赖、调整目录结构——都必须在**同一次提交中**同步更新本 README 的对应章节。
2. **增项即登记**：新增方法、算子、页面、参数或产物时，必须同步更新目录结构、方法表、API 表、参数说明等相关小节。
3. **删项即清理**：删除功能或文件时，必须移除本 README 中对应的描述与链接，避免死链和误导。
4. **提交前自检**：提交前检查本文档中的路径、命令、链接是否与实际代码一致。

此约定同时固化在项目指令文件 `AGENTS.md` 中，供后续任何协作者 / 自动化流程遵循。`AGENTS.md` 另确立三条长期铁律：

5. **后端能力前端全覆盖**：后端新增/变更的变量、参数、常量、输入、输出、API 端点、功能按钮，必须在同一次提交中于前端有真实生效的入口。前端控件由 `catalog.py` 动态渲染，禁止硬编码导致新参数失联；该覆盖关系由 `tests/test_coverage_contract.py` 自动化守护。
6. **前后端必须有单元测试**：非法数据、错误参数、链路断裂须在入口被自动化测试提前发现。后端 `tests/`（pytest）覆盖数据校验全部边界与命令透传；前端 `src/**/*.test.ts(x)`（vitest）覆盖校验报告解析与展示。提交前须 `python -m pytest tests/ -q` 与 `pnpm --dir web/frontend test -- --run` 全绿。
7. **参数与常量的唯一真相源在前端**：所有用户参数、密钥、配置项与常量由前端维护并随请求传入；后端不得从环境变量读取用户参数、不得提供隐藏默认值兜底，密钥只进请求头/请求体、不进 URL/日志/落盘/回显。由 `tests/test_fuyao.py::test_no_env_var_reference_in_source` 等源码级守护。

> 曾有真实案例：后端 `catalog` 返回 `policy_options` 字段但前端 `Catalog` 类型未声明，被覆盖契约测试捕获后修复——这正是铁律 5 的价值。

---

## 16. 自动化测试

项目自带前后端单元测试，是「非法数据提前发现」与「前后端全覆盖」的自动化守门人。

| 层面 | 框架 | 运行命令 | 覆盖范围 |
|---|---|---|---|
| 后端 | pytest + FastAPI TestClient | `python -m pytest tests/ -q` | 296 项：数据校验全部边界（缺列/非数值/负价格/行数不足/恒定价/标的不足/面板稀疏/日期异常）+ 边界专项 23 项（inf/NaN/空数据/单行/大小写列名/零成交量/MIN_ROWS 与 RECOMMENDED_ROWS 精确阈值/横截面日期阈值/数据容器构造期抛错/404/日期越界回退/缺省参数）、官方 gplearn GP 引擎专项（表达式树翻译/非法输入拒绝/预计算特征/single+cross 端到端）、官方 openai SDK 专项（SDK 调用路径/base_url 归一化/响应解析/空响应拒绝）、性能优化等价性 4 项（坐标下降全局最优 + 向量化秩次与 scipy 逐元素一致）、RL 性能专项 12 项（线程数决策/幂等 + 动作掩码缓存正确性 + save_freq 保存频率）、Transformer 专项 11 项（padding 裁剪逐元素等价 + masked 池化忽略 padding + 两模式输出差异 + 工厂装配 pool_mode + 全 padding/满长边界）、求值缓存专项 7 项（开关数值一致 + 命中不重算 + clone 隔离 + 淘汰重算 + 单标的/横截面）、GP 滚动向量化 11 项（sliding_window_view 与逐行循环逐元素一致含 NaN）、Alpha158 向量化 6 项（5 个滚动算子等价 + 边界 + 158 因子完整）、白金迭代 config/backtest 7 项（config GET/POST/reset 三端点 + 未知键过滤 + monkeypatch 隔离写盘 + backtest 自定义表达式/成本参数/负净值不复现复数）、基线可见性 4 项（强基线 alpha158_lgbm_*.json 入池列表 + oos_ic 映射 + top_features 降级展示 + 去重）、任务生命周期 7 项（stop 竞态：SIGTERM 后保持 stopped 不被 rc 覆盖 + 进程已退出容错 + 正常完成仍 done；重启恢复：running/queued→interrupted + 终态保留 + 损坏文件跳过）、API 安全 5 项（generate 相对/绝对路径遍历净化 + n_days 上限 422 + 超限上传 413 且不落盘）、列名别名归一化、上传 400 拦截且不落盘、校验端点三模式、命令构建与参数真实消费、脚本 flag 接受度、算子扩展 24 项（6 启用+8 新增算子数值等价/近零边界 + 解析链路 + expression/config/catalog 三处一致）、新特征字段 16 项（5 字段 OHLCV 派生 + 真实列优先 + 别名归一化 + 单标的/横截面 11 通道 + 表达式求值 + catalog 一致 + TR 真实波幅数值等价/首行退化/横截面按标的分组不串数据/真实 tr 列优先 + ATR 由 Mean/Ema($tr,N) 组合可解析可求值 + catalog ATR 模板）、日志增强 14 项（结构化日志 format/parse 互逆 + RAW 兜底 + StageTracer + 回测 logs/trace 端点 + 日志下载路径安全）、同花顺 fuyao 取数 22 项（信封 code!=0 业务错误/无 key 不发请求/key 只在 header 不进 URL/字段映射 date_ms→date+turnover→amount+真实vwap/停牌空值行丢弃/vwap 退化典型价/日期 UTC+8/无效周期复权/日期先后/key 仅前端传入且 env 无效/env 引用源码级守护/掩码不泄露完整 key/search 缺 key 422+POST body/search+fetch 缺 key 422/fetch 落盘+校验+parquet+路径穿越净化+上游错误 400）、5 方法范围/分类与双口径契约（3 挖掘 + 2 基线，category 合法 + 对比页两类齐全且 Naive 为基线）、基线可见性 +2 项（Naive 列表标注年化收益而非 IC + 详情非空白/收益风险明细/恒定信号无 IC）、Naive 买入持有基线 7 项（净值指标单调递增/回撤/边界 + 单标的上涨下跌数值 + 横截面等权买入不动 + 短数据报错 + CLI 落盘）、Alpha158 全因子表达式 10 项（158 名齐全 + 全部可解析 + 与 pandas 内核逐因子数值/NaN 掩码一致 + 前端预设齐全 + FeatureType 未扩 + 8 新算子语义与三处一致）、收益/回撤落盘 9 项（signal_to_metrics 口径/零信号/空/负净值不复数/成本单调性 + 真实 SharedContext 组合信号集成 + GP 落盘含 trade_metrics + LGBM single/cross 落盘均含真实指标）、收益回撤 API 3 项（列表/详情透传真实指标 + compare 五项三指标齐全） |
| 前端 | vitest + jsdom + testing-library | `cd web/frontend && pnpm test` | 49 项：API 校验报告结构化错误解析（含上传被拒 report 透传、detail 为纯字符串、非 JSON body、report=null、业务失败 ok:false）、validateData 路径编码、校验报告卡片对非法/合格数据的展示与展开、ModeBlock 单口径边界（无问题/stats 缺失/未知 recommend/超多统计项截断为 8）、日志增强 7 项（5 级别着色映射 + LogViewer 结构化/原始回退/空日志 + BacktestTrace 阶段耗时与中间量展示）、fuyao 12 项（key 前端本地维护含掩码/未配置提示/短 key 掩码/sensitive 用 password/catalog 参数渲染/标的检索回写 thscode/缺 key 本地拦截/拉取成功回调/业务与网络失败展示 + api 封装 2 项：search POST body key 不进 URL/fetch 提交含 key）、catalog 契约 4 项（$tr 特征与 ATR 模板 + 158 条 Alpha158 预设 + 方法 category 分类与 naive 基线 + compare 的 Naive 基线标记/零 IC 供图表排除混口径 + compare 三项指标（IC/总收益率/回撤）齐全 + poolDetail 透传真实收益回撤，均由 catalog/API 动态透传，前端零硬编码渲染）、涨红跌绿配色工具 3 项（pnlColorClass/pnlColorHex 正负零与 null 兜底，四页收益着色统一走单一真相源） |

**关键守护点**：

- **非法数据入口拦截**：`tests/test_validate.py` 对每一种不规范数据断言其被 `validate_single` / `validate_cross` 判为不可用并给出具体原因；`tests/test_api.py` 断言不规范上传返回 400 且**坏文件不落盘**；`tests/test_edge_cases.py` 覆盖临界边界。
- **边界排查实战成果**：边界专项测试曾捕获一个真实缺陷——单个 `inf`（无穷大）值会被 `np.isfinite` 从有效行静默剔除，而 `_check_numeric` 只统计 `isna` 未统计 `isinf`，导致含 `inf` 的数据仍被判为可用。已修复：`_check_numeric` 新增 `non_finite_cells` 统计并对 `inf` 报错，与 `NaN` 处理对齐。这正是"边界条件排查"的价值——普通用例发现不了、却会在真实脏数据上中招的问题被自动化拦在入口。
- **参数不悬空**：`tests/test_command_build.py` + `tests/test_coverage_contract.py` 断言 `catalog.py` 暴露的每个参数都被 `_build_command` 读取、生成的每个 `--flag` 都被目标脚本 argparse 接受、每种参数类型前端都能渲染。
- **前后端契约**：`tests/test_coverage_contract.py` 断言后端每个 `/api` 端点前端都有封装、后端无孤儿调用、`catalog` 每个顶层字段前端类型都有声明、方法集合恰为 5 种（3 挖掘 + 2 基线，`category` 合法；DSO/HARLA/独立 Alpha158 不得复活）、对比页两类齐全且 Naive 为基线、全部方法双口径元数据一致。全链路表达歧义修复由 `test_pool_baseline_visibility.py`（Naive 列表口径与详情非空白）与前端 `api.test.ts`（compare 的 Naive 基线标记）守护。
- **Alpha158 表达式契约**：`tests/test_alpha158_expressions.py` 断言 158 条官方因子表达式全部可解析、与 pandas 内核逐因子数值及 NaN 掩码一致、前端预设齐全且 `FeatureType` 没有因 Alpha158 增项而扩通道。

`pytest.ini` 已隔离本环境中损坏的第三方 pytest 插件，`python -m pytest tests/ -q` 开箱即用。

---

## 17. 挖掘性能优化

对挖掘循环做真实 profiling 后，定位并消除了两个数量级热点，均以"数值等价 / 数学更优"为前提，由单测守护正确性。

### 17.1 因子池权重求解：Adam 迭代 → 坐标下降（约 19×）

- **问题**：`MseAlphaPool.optimize()` 用 `torch.optim.Adam` 迭代求解带 L1 正则的组合权重，收敛判据过松，每次入池实测跑数百至数千步 backward，占整个挖掘约 **98%** 时间。
- **方案**：该目标 `wᵀMw - 2wᵀr + α||w||₁` 对权重 w 是凸二次型（M 为对称半正定的 mutual-IC 矩阵）。改用坐标下降精确求解：固定其余维度时 `w_j = soft_threshold(r_j - Σ_{k≠j} M[j,k]·w_k, α/2) / M[j,j]`，几十次扫描即收敛，解不劣于 Adam（数学最优）。ICIR 目标的 `MeanStdAlphaPool` 非凸，仍保留 Adam。
- **结果**：单次 evaluate（含入池）从 **92.3ms → 4.8ms（19×）**，后端测试总时长 22s → 14s。

### 17.2 批量秩次计算：逐行 scipy → 纯 torch 向量化（约 13.5×）

- **问题**：`correlation.py` 逐行 `.cpu().numpy()` + `scipy.stats.rankdata` 做并列平均秩，横截面 RankIC 单次约 27ms，而 Pearson 仅 0.14ms（相差 190 倍）。
- **方案**：改为纯 torch 批量 average-rank——稳定排序后对并列组用 scatter 聚合求平均秩，NaN 填 +inf 排末尾再清零。语义与 scipy 官方 `rankdata(method="average")` 逐元素一致（含大量并列与 NaN，测试 max_err=0）。scipy 保留在单测中做交叉验证。
- **结果**：`batch_spearmanr(300×50)` 从 **1.307s/50次 → 0.097s/50次（13.5×）**。

### 17.3 RL 训练专项优化（约 34%）

对 `MaskablePPO.learn` 单独 profile（`learn` 占训练 71%，其中 `collect_rollouts` 与 `train` 各半）后，做了三项实测有效的优化，均不改变挖掘语义：

- **(a) PyTorch 线程数治理（最大头）**：SB3 的 PPO 是小批量 backward + batch=1 单条前向，不适合「一核一线程」。实测同一 4096 步任务：8 线程 **22.3s**（超订灾难）、默认 5 线程 **10.2s**、4 线程 **8.9s**，配合 inter-op=1 降到 **7.6s（约 34%）**。新增 `alphagen/utils/threads.py`，`train.py` 入口按 `min(CPU核数, 上限4)` 自动设置 intra-op 线程、inter-op 固定 1；前端暴露 `torch_threads`（0=不干预）与 `save_freq` 两个可调参数。
- **(b) 动作掩码缓存**：`_valid_action_types()` 是表达式 builder 状态的纯函数，但 SB3 每步调用两次（`step` 返回 + `predict` 前）。在 `AlphaEnvCore` 缓存结果，仅在 `reset`/`add_token` 时失效，实测直测 20 步内 41 次调用中 26 次命中缓存（计算量减半以上）。
- **(c) 模型保存频率可配置**：`EvalCallback` 原本每个 rollout 都 `model.save`（含优化器状态，4~6ms/次），新增 `save_freq` 控制完整模型保存间隔；轻量因子池 JSON 仍每个 rollout 都写，保留完整快照。

### 17.4 Transformer 策略网络专项提速（短序列 2~4×）

17.3 的优化针对默认 LSTM 与挖掘引擎；注意力网络（`transformer`/`decoder`）有**两个特有瓶颈**未被覆盖，单独处理：

- **(a) padding 裁剪**：旧实现对满 16 个 token 做 O(seq²) 自注意力，而 RL 早期表达式常仅 1~3 个 token。现裁剪到 batch 内真实最长序列；严格证明裁剪不改变任何有效 token 的 encoder 输出（误差 < 1e-6）。前向实测 batch=128/表达式长2 从 **10.68ms → 2.49ms（4.30×）**，长5 从 12.13ms → 5.95ms（2.04×）。
- **(b) masked 池化（正确性修复）**：旧 `res.mean(dim=1)` 把 padding 位置的非零表示算入，稀释真实信号（与 masked 差异达 1.3）。新增 `pool_mode`：`masked`（默认）只对有效位置求平均，`mean` 保留旧行为供 A/B。
- 实现于 `policy.py` 的 `_pool_valid()` + 两个注意力网络 forward；Web catalog 暴露 `pool_mode`（仅 transformer/decoder 显示），`_policy_args` 透传 `--pool_mode`。240 步真实训练链路（CPU）验证跑通。

### 17.5 全算法共享基础设施提速（覆盖全部 4 算法）

17.1~17.4 之外，对 RL / GP / LLM / Alpha158+LGBM **共用**的评价与预处理链路再榨一轮：

- **(a) 表达式求值缓存（最大头，影响全部算法）**：profiling 发现挖掘中同一表达式被反复求值——LLM 40 轮实验中 `evaluate_alpha` 调用 2263 次但仅 104 个唯一表达式（**重复率 95.4%**，单个高频因子被算 122 次）。一个 calculator 绑定固定 data/target，`evaluate_alpha` 是纯函数，故在 `TensorAlphaCalculator` 加带容量上限（4096）的缓存，返回 `clone` 杜绝调用方污染。实测 LLM 挖掘 **1.079s → 0.676s（1.60×）**，best_ic 差异 0；GP 端到端 **1.533s → 0.830s（1.85×，叠加下项）**。可通过 `use_cache=False` 关闭。
- **(b) GP 预计算滚动向量化**：`gp_gplearn._rolling_apply` 的 Mean/Std 原为 O(T) 次 Python 循环 + nanmean/nanstd，改用 `sliding_window_view` 向量化，单标的 **9ms→0.09ms（100×+）**、面板 6×，逐元素等价（含 NaN 窗口）。
- **(c) Alpha158 滚动算子向量化**：`_rolling_slope/rsquare/resi/idxmax/idxmin` 原用 pandas `rolling.apply` 逐窗口回调（占 computation 84%），改 `sliding_window_view` 后 `compute_alpha158` **194ms → 34.6ms（5.6×）**，逐元素等价（含退化方差/NaN 语义），158 因子集合不变。
- 评估后**未采纳**：坐标下降增量更新（普遍仅 3~5%、病态矩阵略快，但改动核心求解器风险收益不划算，保持已验证稳定的实现）；ExpressionParser 构造（仅 0.0037ms，非热点）。

### 17.6 评估后未采纳的优化（诚实记录）

- **策略网络 forward 轻量化（LSTM）**：拆解实测 `beg/cat/long` 仅占 1.6%、`emb+pos` 占 4%，**94% 是 `torch.lstm` 的 C++ kernel**——Python 层微优化无价值且会改变数值语义，不碰。（Transformer 不同，见 17.4。）
- **`torch.compile`**：本次 2048 步短任务首次编译约 16s，稳态单条前向 251us 反而慢于 eager（221us，LSTM 是 memory-bound，inductor 无收益），不接入。
- **nested tensor 快速路径（Transformer）**：把 leaky_relu 换成字符串 `relu` 可启用 `nn.TransformerEncoder` 的 nested tensor，但实测反而更慢（4.44ms vs 4.21ms）且改变激活函数数值语义，不采纳；保留告警。
- **坐标下降进一步向量化**：`np.where` 版反而更慢（0.836ms vs 0.342ms）；增量更新仅 3~5%，风险收益不划算，不引入。
- **import 冷启动**：`torch._dynamo/inductor` 首次 import 约 1.7s 是一次性成本，多轮训练摊薄；Web 以子进程训练，每次调用独立进程无法跨训练摊薄，但相对训练本身占比小。

**正确性守护**：`test_perf_optimizations.py`（4 项）+ `test_rl_threads.py`（5 项）+ `test_rl_action_mask_cache.py`（4 项）+ `test_rl_save_freq.py`（3 项）+ `test_rl_transformer_perf.py`（11 项）+ `test_eval_cache.py`（7 项，开关数值一致 / 命中不重算 / clone 隔离 / 淘汰重算 / 单标的+横截面）+ `test_gp_rolling_vectorized.py`（11 项）+ `test_alpha158_speed.py`（6 项）。所有优化均不改变对外 IC 契约与动作合法性；端到端四算法均验证正常：GP best_ic=0.2442、LLM best_ic=0.2193、Transformer RL best_ic=0.25、Alpha158+LGBM oos_ic=0.1145。
