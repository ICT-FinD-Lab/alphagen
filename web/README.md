# AlphaGen Studio — Web 看板

前后端分离的因子挖掘控制台，覆盖 AlphaGen 后端的**全部选项与功能**。

## 技术栈

- **后端**：FastAPI（把后端所有能力封装为 REST API）
- **前端**：React + Vite + TypeScript + Tailwind CSS + shadcn/ui
- **看板风格**：shadcn dashboard-01 官方看板（侧边栏 + 顶栏 + KPI 卡片 + 图表 + 表格）
- **图表**：Recharts · **图标**：lucide-react

## 启动

```bash
# 方式一：一键启动
bash web/start.sh

# 方式二：分别启动
# 后端
cd /workspace/alphagen && PYTHONPATH=. uvicorn web.api.main:app --host 0.0.0.0 --port 8000
# 前端（新终端）
cd web/frontend && pnpm install && pnpm run dev
```

- 前端看板：<http://localhost:5173>
- 后端 API 文档：<http://localhost:8000/docs>

> Vite 开发模式通过 proxy 把 `/api` 转发到后端；生产构建后由 FastAPI 同源托管 `frontend/dist`。

## 功能覆盖（前端页面 ↔ 后端能力）

| 页面 | 覆盖的后端功能 / 选项 |
|---|---|
| **总览** | KPI、净值曲线、方法 IC 对比、任务状态、运行环境 |
| **因子挖掘** | 全部 5 种方法（单标的RL / 横截面RL+HARLA / 纯LLM / GP / DSO）及其**全部参数**（动态渲染 int/float/bool/select/datafile 控件），命令预览、异步启动、实时日志与进度、停止任务 |
| **表达式实验室** | 28 个算子、6 类字段、时间窗、常数的组件库；前缀语法编辑与校验；实时计算 **IC / RankIC / ICIR / 滚动IC 曲线** |
| **因子池** | 保存的因子池列表、表达式/权重/IC 明细、权重分布图 |
| **数据管理** | CSV/Parquet/Feather 上传与预览、示例数据生成（覆盖各标的接入） |
| **回测** | QlibBacktest 全部参数 + 择时简化回测，净值曲线与夏普/年化/回撤/胜率 |
| **方法对比** | 4+1 种方法的 IC/RankIC、速度、数据依赖、优劣势矩阵 |
| **设置与状态** | config.py 全局配置、默认算子集合、依赖状态、设备信息 |

## 策略网络"换脑子"（RL 因子挖掘）

RL 方法的 PPO 特征提取网络可一键切换，动作屏蔽 / 因子池 / PPO 训练逻辑完全不变，只换"大脑"结构：

| 选项 | 网络类 | 特点 |
|---|---|---|
| `lstm`（默认） | `LSTMSharedNet` | 原论文默认，参数少、训练快，内置时序归纳偏置 |
| `transformer` | `TransformerSharedNet` | 自注意力捕捉长程依赖，表达力强，更吃数据与算力 |
| `decoder` | `Decoder` | Transformer 解码器式编码器（带 LayerNorm），可做对比实验 |

- 在**因子挖掘页 → 参数配置 → 策略网络(换脑子)** 下拉选择；选 `transformer`/`decoder` 时会额外展开"注意力头数 n_head / 前馈维度 d_ffn"。
- 可调超参：`n_layers`（层数）、`d_model`（隐藏维度）、`n_head`（头数）、`d_ffn`（前馈维度）、`dropout`。约束：`d_model` 必须能被 `n_head` 整除。
- 工厂函数在 `alphagen/rl/policy.py:build_features_extractor`；`single_asset/train.py` 与 `scripts/rl.py` 均已接入 `--policy` 命令行参数。
- 后端已实测三种网络均可构造并完成小步训练；切换仅影响网络，不影响 IC 评价与因子池去重逻辑。

## 数据来源

- 元数据（算子/字段/参数定义）来自 `web/api/catalog.py`，逐一对照后端源码整理
- 单标的表达式求值用 `single_asset/calculator.py` 的时序 IC 口径
- 横截面方法（RL/GP/DSO/LLM）的命令直接调用原项目脚本；这些需要 Qlib 行情数据（`~/.qlib/qlib_data/cn_data`）
- 若前端启动训练时提示依赖缺失，按 `web/api/main.py` 中各 `entry` 安装对应依赖

## 目录结构

```
web/
├── api/
│   ├── main.py          # FastAPI 全部路由（元数据/表达式/数据/训练/因子池/回测/系统）
│   ├── catalog.py       # 后端能力目录（前端据此动态渲染）
│   └── demo/            # 示例数据与示例因子池、任务持久化
├── frontend/
│   ├── src/
│   │   ├── components/ui/      # shadcn 组件
│   │   ├── components/layout/  # AppShell（sidebar + header）
│   │   ├── pages/              # 8 个功能页面
│   │   └── lib/                # API 客户端 + 类型
│   └── dist/                   # 生产构建（由 FastAPI 托管）
├── start.sh
└── README.md
```
