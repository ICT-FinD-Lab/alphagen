# AlphaGen Studio（中文版）

<p align="center"><img src="images/logo.jpg" width=275 /></p>

> **一句话**：用强化学习自动生成数学公式选股因子（公式化 Alpha）。本项目在原版之上改造成**面向单标的 / 横截面的因子挖掘平台**：3 种自动挖掘方法（RL / GP / LLM）+ 2 种对照基线（Alpha158+LightGBM / Naive 买入持有），全部支持 `--mode single|cross` 双口径，配套前后端分离的可视化看板，零基础也能走完「准备数据 → 配置参数 → 挖掘 → 评估 → 回测」闭环。

代码源自论文 [Generating Synergistic Formulaic Alpha Collections via RL](https://dl.acm.org/doi/10.1145/3580305.3599831)（KDD 2023 ADS），及扩展工作 [HARLA](https://doi.org/10.1007/S11704-025-41061-5)。

- 原版：<https://github.com/ICT-FinD-Lab/alphagen>
- 本 fork（持续改造）：<https://github.com/huyonghao/alphagen>

> **文档分工**：本 README 是精简版，聚焦上手与常用入口。**历次改造决策、性能优化实测数据、完整测试清单、API/参数逐条说明**见 [ARCHIVE.md](ARCHIVE.md)（归档原文，信息 100% 保留）。查「某个设计为什么这么做」「某项优化的数据」「全部测试点」请检索归档。

---

## 目录

1. [这个改造版做了什么](#1-这个改造版做了什么)
2. [核心概念](#2-核心概念)
3. [快速开始](#3-快速开始)
4. [数据格式](#4-数据格式)
5. [五种方法：3 挖掘 + 2 基线](#5-五种方法3-挖掘--2-基线)
6. [特征与算子](#6-特征与算子)
7. [Web 看板](#7-web-看板)
8. [配置与参数真相源](#8-配置与参数真相源)
9. [回测与指标](#9-回测与指标)
10. [依赖](#10-依赖)
11. [测试](#11-测试)
12. [维护约定（铁律）](#12-维护约定铁律)

---

## 1. 这个改造版做了什么

| 维度 | 改造 |
|---|---|
| 数据 | CSV / Parquet；单标的时序 + 横截面 long 面板双口径；导入即校验（pandera），脏数据在入口被拦截 |
| 方法 | 保留 3 挖掘（RL/GP/LLM）+ 2 基线（Alpha158+LGBM/Naive）；移除 DSO/HARLA/独立 Alpha158（环境不兼容或已被覆盖） |
| 依赖 | 全部换 Python 3.11 可用的官方库（gplearn / openai / sb3-contrib / lightgbm / pandera / scipy），彻底移除冒牌 qlib |
| 看板 | React + FastAPI 八页面，catalog 驱动前端动态渲染，参数零硬编码 |
| 性能 | 坐标下降求解权重（19×）、纯 torch 秩次（13.5×）、求值缓存（1.6~1.85×）、滚动向量化（17~100×）等，详见 ARCHIVE 第 17 章 |
| 测试 | 后端 296 项 pytest + 前端 49 项 vitest，前后端全覆盖契约守护 |

> 完整决策脉络、性能实测、精简清单见 [ARCHIVE.md](ARCHIVE.md)。

## 2. 核心概念

- **表达式（Alpha）**：前缀 DSL，如 `Div(Sub($close, Ref($close, 20)), Mean($tr, 20))`。由 `ExpressionParser` 解析为表达式树。
- **特征（Feature）**：表达式可用的行情通道，11 个（`$open/$close/$high/$low/$volume/$vwap` + `$amount/$return/$turnover_rate/$adj_close/$tr`），均可由 OHLCV 派生。
- **算子（Operator）**：树上的运算节点，44 个（一元 8 / 二元 8 / 滚动 33），全部默认启用。
- **因子池**：挖掘方法把候选表达式按 IC 评价后纳入池，组合权重由坐标下降精确求解。
- **IC / RankIC**：因子与未来收益的相关性，作为评价与奖励口径；单标的时序与横截面共用同一套函数，可直接横向比较。
- **口径**：`--mode single`（单标的时序 IC）/ `--mode cross`（横截面面板 IC）；标签统一 `close[t+h]/close[t]-1`，训练与样本外之间留 `h` 天 gap 防未来函数。

## 3. 快速开始

### 安装

```bash
cd alphagen
python -m pip install -r requirements.txt
python -m pip install lightgbm==4.7.0   # Alpha158+LGBM 基线所需
cd web/frontend && pnpm install          # 仅看板 / 前端测试需要
```

Python 3.11。最小自检：`PYTHONPATH=. python -m single_asset.smoke_test`。

### 命令行挖掘（任选其一）

```bash
# ① 强化学习（MaskablePPO，推荐）
python -m single_asset.train --data <数据.csv> --target_horizon 5

# ② GP（官方 gplearn） / ③ LLM（无 key 时用内置启发式提案器）
python -m single_asset.all_methods --method gp  --data <数据.csv>
python -m single_asset.all_methods --method llm --data <数据.csv>

# ④ 强基线 Alpha158 + LightGBM
python -m single_asset.alpha158_lgbm --mode single --data <数据.csv>

# ⑤ Naive 买入持有基线（样本外首日买入后不动）
python -m single_asset.naive_baseline --mode single --data <数据.csv>

# 任一方法切横截面：long 面板 CSV + --mode cross
python -m single_asset.train --mode cross --data <面板.csv>
```

查看全部参数：`python -m single_asset.train --help`、`python -m single_asset.all_methods -h`、`python -m single_asset.alpha158_lgbm -h`。

### Web 看板（推荐新人）

Linux / macOS：

```bash
# 后端 http://localhost:8000 + 前端 http://localhost:5173（API 文档 /docs）
bash web/start.sh
# 停止：pkill -f 'uvicorn web.api.main' ; pkill -f 'vite'
```

Windows（双击 `web\start.bat`，或在项目根目录执行）：

```bat
web\start.bat
```

Windows 脚本（`web/start.bat`）双击即用，会**全自动**处理环境：
- **自动装依赖**：缺 Python 包时 `pip install -r requirements.txt`；缺 pnpm 时用 corepack/npm 自动装；缺前端 `node_modules` 时自动 `pnpm install`。
- **自动清端口**：启动前检测 8000 / 5173，被占用则 `taskkill` 掉占用进程再启动，无需手动处理。
- **不闪退**：缺 Python 时给出明确提示并停留；后端/前端各开一个窗口显示实时日志，关闭这两个窗口即停止服务。访问地址与上面相同。

前置条件：需先装好 **Python 3.9+**（勾选 Add Python to PATH）与 **Node.js 20+**；这两个运行时本身无法脚本自动安装，其余依赖全自动。若双击后窗口一闪而过，请改用 cmd 在根目录执行 `web\start.bat` 查看报错。

产物（`*_pool.json`、`alpha158_lgbm_*.json`、`naive_*.json`）默认在 `./out/single_asset/`。

## 4. 数据格式

| 口径 | 格式 | 必需列 |
|---|---|---|
| single | 单标的时序 CSV/Parquet，index 为日期 | `open/high/low/close/volume` |
| cross | long 面板 CSV/Parquet，每行一个 (date, instrument) | 上述 5 列 + `date` + `instrument` |

可选列：`amount/turnover_rate/adj_close/vwap`（有真实值优先，否则从 OHLCV 派生）。导入时自动校验缺列、非数值、inf/NaN、负价格、行数不足、面板标的不足等，并给出口径推荐（详见 ARCHIVE 第 5 章）。

## 5. 五种方法：3 挖掘 + 2 基线

| 类别 | 方法 | key | 入口 | 产出 |
|---|---|---|---|---|
| 挖掘 | RL（推荐） | `single_asset_rl` | `single_asset.train` | 新表达式 + 因子池 |
| 挖掘 | GP（官方 gplearn） | `gp` | `all_methods --method gp` | 新表达式 + 因子池 |
| 挖掘 | 纯 LLM 迭代 | `llm_only` | `all_methods --method llm` | 新表达式 + 因子池 |
| 基线 | Alpha158 + LightGBM | `alpha158_lgbm` | `single_asset.alpha158_lgbm` | 预测值、oos_ic、特征重要性（不挖新表达式） |
| 基线 | Naive 买入持有 | `naive` | `single_asset.naive_baseline` | 收益/夏普/回撤（恒定信号，IC=0） |

- **挖掘方法**回答「能否自动找到比手工因子更强的表达式」；**基线**回答「经典手工因子 + 强模型/不折腾，已经能做到多好」，是需超越的 benchmark（不是代码基类）。
- 三者评价与入池完全一致，差别只在「如何生成候选表达式」。全部双口径、共用目标与 IC 函数。
- 公平性与移除方法的理由见 ARCHIVE 第 6 章。

## 6. 特征与算子

**11 个特征**（`FeatureType` 唯一真相源）：基础 6 个 `OPEN/CLOSE/HIGH/LOW/VOLUME/VWAP`（数值与原版一致，兼容历史表达式）+ 派生 5 个 `AMOUNT/RETURN/TURNOVER_RATE/ADJ_CLOSE/TR`。派生字段可由 OHLCV 自动补齐，缺列回退；`TR`（真实波幅）无窗口，ATR 由 `Mean/Ema($tr,N)` 按前端指定窗口组合，不把带窗口因子焊成特征洪流。

**44 个算子**（`expression.Operators` = `config` = `catalog` 三处一致）：

| 类别 | 数量 | 成员 |
|---|---|---|
| 一元 | 8 | Abs, Sign, Log, Sqrt, Inverse, Sin, Cos, CSRank |
| 二元 | 8 | Add, Sub, Mul, Div, Pow, Mod, Greater, Less |
| 滚动（含 Alpha158 缺口） | 28 | Ref, Mean, Sum, Std, Var, Skew, Kurt, Max, Min, Med, Mad, Rank, ArgMax, ArgMin, Delta, WMA, EMA, Cov, Corr, Beta, Slope, Rsquare, Resi, Quantile20, Quantile80, TSRank, IdxMax, IdxMin |

数值安全（近零置 0 / isfinite 掩码 / EPS）、向量化、求值缓存等实现细节见 ARCHIVE 第 10.1、17 章。Alpha158 全 158 因子以表达式预设入库（共 169 条预设），基线仍走 pandas 快内核。

## 7. Web 看板

React + Vite + TypeScript + Tailwind + Recharts（前端），FastAPI + uvicorn（后端）。八个页面：总览 `/`、数据 `/data`、表达式实验室 `/expression`、因子挖掘 `/mining`、因子池 `/pool`、回测 `/backtest`、方法对比 `/compare`、设置 `/settings`。

主要 API（完整清单与参数见 ARCHIVE 第 8.3 章）：

| 组 | 端点 |
|---|---|
| 目录/状态 | `GET /api/catalog`、`/api/health`、`/api/system/status`、`/api/config` |
| 数据 | `POST /api/data/upload`、`/api/data/validate`、`/api/data/generate`、`/api/data/fuyao/search`、`/api/data/fuyao/fetch`；`GET /api/data/list`、`/api/data/preview` |
| 表达式 | `POST /api/expression/parse`、`/api/expression/evaluate` |
| 训练 | `POST /api/train/start`；`GET /api/train/list`、`/api/train/status/{id}`、`/api/train/log/{id}`；`POST /api/train/stop/{id}` |
| 因子池/回测/对比 | `GET /api/pool/list`、`/api/pool/detail`、`/api/methods/compare`；`POST /api/backtest/run` |

同花顺 fuyao 行情接入：API Key 仅由前端传入（header/body），不进 URL/日志/落盘/回显；详见 ARCHIVE 第 10.2 章。

## 8. 配置与参数真相源

- 所有用户参数、密钥、常量由前端维护并随请求传入；后端不读环境变量取用户参数、不留隐藏默认值（`tests/test_fuyao.py` 源码级守护）。
- `web/api/catalog.py` 是参数/算子/特征/预设的**结构化真相源**，前端据此动态渲染表单；`tests/test_coverage_contract.py` 守护「catalog 每个字段前端都有声明、后端每个 API 前端都有封装、方法集合恰为 5 种」。
- 全局配置（Settings 页）：`GET/POST /api/config`、`POST /api/config/reset`。

## 9. 回测与指标

单标的用「信号 → z-score → tanh 仓位 → 扣双边成本 → 净值」的择时简化回测（非 Qlib 多股票组合策略）；横截面为等权组合。指标：`total_return/annual_return/max_drawdown/sharpe/win_rate`。各方法训练产物在样本外信号上落盘真实 `trade_metrics`（统一口径纯函数 `single_asset/trade_metrics.py`），方法对比页的 IC/收益/回撤为示意值，真实值在因子池页查看。

`POST /api/backtest/run` 返回净值曲线、`logs` 与 `trace`；回测页「基准净值」即 Naive 基线，用于直观判断是否跑赢「不折腾」下限。历史产物无 `trade_metrics` 字段显示「—」，不编造。收益/回撤落盘与三页展示的决策见 ARCHIVE 第 10.7 章。

## 10. 依赖

| 用途 | 库 |
|---|---|
| RL / 动作掩码 | `sb3_contrib.MaskablePPO` + `gymnasium` |
| 策略网络 | PyTorch `nn.LSTM` / `nn.TransformerEncoder` + SB3 `BaseFeaturesExtractor` |
| 因子池求解 | 坐标下降（凸目标）+ `np.linalg.lstsq`；ICIR 用 `torch.optim.Adam` |
| GP | `gplearn==0.4.3` |
| LLM | `openai==3.68.0` SDK（任意 OpenAI-compatible 端点） |
| 基线 | `lightgbm==4.7.0` |
| 统计基准 | `scipy==1.17.1`（主链路已向量化，scipy 仅做单测交叉验证） |
| 数据校验 | `pandera==0.26.0` |

**Qlib 依赖已彻底移除**（旧 `qlib` 实为冒牌包）。完整版本锁定与「换官方库」清单见 ARCHIVE 第 12 章。

## 11. 测试

```bash
python -m pytest tests/ -q                 # 后端 296 项
cd web/frontend && pnpm test               # 前端 49 项（vitest）
cd web/frontend && pnpm run build          # 前端构建
```

覆盖：数据校验边界、四算法官方库链路、IC/ICIR、性能优化数值等价、算子/特征扩展、日志、fuyao、方法分类、Naive/收益回撤落盘、前后端全覆盖契约。逐条清单与守护点见 ARCHIVE 第 16 章。`pytest.ini` 已隔离环境中损坏的第三方插件，开箱即用。

## 12. 维护约定（铁律）

> 本 README 与 [ARCHIVE.md](ARCHIVE.md) 共同构成项目文档；任何调整都必须在同一次提交中同步到位。

1. **调整即同步**：新增/删除文件、改签名、增减参数、变更 API/依赖/目录，必须同步 README（重大背景变更同时归档到 ARCHIVE.md）。
2. **增项即登记 / 删项即清理**：新增或删除方法、算子、页面、参数、产物，同步更新对应章节，不留死链。
3. **后端能力前端全覆盖**：后端变量/参数/常量/输入/输出/API/按钮必须在同一次提交中有真实生效的前端入口，由 `test_coverage_contract.py` 守护。
4. **前后端必须有单测**：非法数据、错误参数、链路断裂须在入口被自动化测试发现。
5. **参数与常量唯一真相源在前端**：用户参数/密钥/配置/常量由前端维护并随请求传入；后端不读环境变量取用户参数、不留隐藏默认值，密钥只进请求头/体。

上述铁律固化于 `AGENTS.md`。曾有真实案例：`catalog` 返回字段但前端类型未声明，被覆盖契约测试捕获后修复——这正是铁律 3 的价值。

---

## 引用与致谢

原始论文与 HARLA 见文首链接。第三方库均按其官方许可证使用；源码精简过程与排查报告见 [ARCHIVE.md](ARCHIVE.md) 及 `docs/` 目录。
