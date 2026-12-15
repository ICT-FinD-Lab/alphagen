"""
后端能力目录（catalog）。
把 AlphaGen 后端所有「可调选项 / 功能」集中描述成结构化数据，
前端据此动态渲染控件，保证前端覆盖后端的每一个选项。

数据来源：
  - alphagen/config.py                (OPERATORS / DELTA_TIMES / CONSTANTS / MAX_*)
  - alphagen/data/expression.py       (算子元数、类别)
  - alphagen/data/feature_type.py     (FeatureType 枚举)
  - single_asset/train.py             (RL 参数：MaskablePPO + 换脑子)
  - single_asset/all_methods.py       (GP / LLM 参数；GP 走官方 gplearn)
  - single_asset/gp_gplearn.py        (官方 gplearn 引擎参数)
  - single_asset/alpha158_lgbm.py     (Alpha158+LightGBM 强基线参数)
  - single_asset/naive_baseline.py    (买入持有 Naive 基线参数)

本项目共 5 种方法，明确分两类（均支持 single/cross 双口径）：
  - 挖掘方法 mining（产出新因子表达式，3 种）：RL / GP / LLM
  - 基线方法 baseline（对照用，不挖掘新因子，2 种）：Alpha158+LightGBM / Naive 买入持有
基线是"要超越的目标"，不是代码意义上的基类；Naive 是最朴素的"买入后不动"参照。
"""
from typing import Any, Dict, List

from web.api.config_store import schema_for_catalog
from single_asset.alpha158_official import alpha158_expressions

# ---------------------------------------------------------------------------
# 1. 算子全集（含元数 / 类别 / 中文说明）。Operators = config.OPERATORS 默认启用
# ---------------------------------------------------------------------------
# 类别: unary 一元 / binary 二元 / rolling 滚动(带时间窗) / pair_rolling 双序列滚动
OPERATORS: List[Dict[str, Any]] = [
    # ---- 一元 ----
    {"name": "Abs", "arity": 1, "kind": "unary", "desc": "绝对值", "enabled": True},
    {"name": "Sign", "arity": 1, "kind": "unary", "desc": "符号函数", "enabled": True},
    {"name": "Log", "arity": 1, "kind": "unary", "desc": "自然对数", "enabled": True},
    {"name": "Sqrt", "arity": 1, "kind": "unary", "desc": "平方根(对绝对值,避免负数NaN)【新】", "enabled": True},
    {"name": "Inverse", "arity": 1, "kind": "unary", "desc": "倒数 1/x(近零置0)【新】", "enabled": True},
    {"name": "Sin", "arity": 1, "kind": "unary", "desc": "正弦(周期性信号,弧度)【新】", "enabled": True},
    {"name": "Cos", "arity": 1, "kind": "unary", "desc": "余弦(周期性信号,弧度)【新】", "enabled": True},
    {"name": "CSRank", "arity": 1, "kind": "unary", "desc": "横截面排名", "enabled": True},
    # ---- 二元 ----
    {"name": "Add", "arity": 2, "kind": "binary", "desc": "相加", "enabled": True},
    {"name": "Sub", "arity": 2, "kind": "binary", "desc": "相减", "enabled": True},
    {"name": "Mul", "arity": 2, "kind": "binary", "desc": "相乘", "enabled": True},
    {"name": "Div", "arity": 2, "kind": "binary", "desc": "相除", "enabled": True},
    {"name": "Pow", "arity": 2, "kind": "binary", "desc": "幂运算", "enabled": True},
    {"name": "Mod", "arity": 2, "kind": "binary", "desc": "取模 lhs%rhs(近零置0)【新】", "enabled": True},
    {"name": "Greater", "arity": 2, "kind": "binary", "desc": "取两者较大 (Max)", "enabled": True},
    {"name": "Less", "arity": 2, "kind": "binary", "desc": "取两者较小 (Min)", "enabled": True},
    # ---- 滚动(带时间窗) ----
    {"name": "Ref", "arity": 1, "kind": "rolling", "desc": "引用 N 日前的值", "enabled": True},
    {"name": "Mean", "arity": 1, "kind": "rolling", "desc": "N 日均值", "enabled": True},
    {"name": "Sum", "arity": 1, "kind": "rolling", "desc": "N 日求和", "enabled": True},
    {"name": "Std", "arity": 1, "kind": "rolling", "desc": "N 日标准差", "enabled": True},
    {"name": "Var", "arity": 1, "kind": "rolling", "desc": "N 日方差", "enabled": True},
    {"name": "Skew", "arity": 1, "kind": "rolling", "desc": "N 日偏度", "enabled": True},
    {"name": "Kurt", "arity": 1, "kind": "rolling", "desc": "N 日峰度", "enabled": True},
    {"name": "Max", "arity": 1, "kind": "rolling", "desc": "N 日最大值", "enabled": True},
    {"name": "Min", "arity": 1, "kind": "rolling", "desc": "N 日最小值", "enabled": True},
    {"name": "Med", "arity": 1, "kind": "rolling", "desc": "N 日中位数", "enabled": True},
    {"name": "Mad", "arity": 1, "kind": "rolling", "desc": "N 日平均绝对偏差", "enabled": True},
    {"name": "Rank", "arity": 1, "kind": "rolling", "desc": "N 日时序排名", "enabled": True},
    {"name": "ArgMax", "arity": 1, "kind": "rolling", "desc": "窗口内最大值位置(距最高点天数)【新】", "enabled": True},
    {"name": "ArgMin", "arity": 1, "kind": "rolling", "desc": "窗口内最小值位置(距最低点天数)【新】", "enabled": True},
    {"name": "Delta", "arity": 1, "kind": "rolling", "desc": "N 日变化量", "enabled": True},
    {"name": "WMA", "arity": 1, "kind": "rolling", "desc": "加权移动平均", "enabled": True},
    {"name": "EMA", "arity": 1, "kind": "rolling", "desc": "指数移动平均", "enabled": True},
    # ---- 双序列滚动 ----
    {"name": "Cov", "arity": 2, "kind": "pair_rolling", "desc": "N 日协方差", "enabled": True},
    {"name": "Corr", "arity": 2, "kind": "pair_rolling", "desc": "N 日相关系数", "enabled": True},
    {"name": "Beta", "arity": 2, "kind": "pair_rolling", "desc": "CAPM Beta=Cov/Var(近零置0)【新】", "enabled": True},
    # ---- Alpha158 缺口：单输入滚动（隐式时间轴/分位/排名/极值位置）----
    {"name": "Slope", "arity": 1, "kind": "rolling", "desc": "Alpha158 BETA：价格对时间轴回归斜率【新】", "enabled": True},
    {"name": "Rsquare", "arity": 1, "kind": "rolling", "desc": "Alpha158 RSQR：时间回归 R²【新】", "enabled": True},
    {"name": "Resi", "arity": 1, "kind": "rolling", "desc": "Alpha158 RESI：末日回归残差【新】", "enabled": True},
    {"name": "Quantile20", "arity": 1, "kind": "rolling", "desc": "Alpha158 QTLD：20% 分位数【新】", "enabled": True},
    {"name": "Quantile80", "arity": 1, "kind": "rolling", "desc": "Alpha158 QTLU：80% 分位数【新】", "enabled": True},
    {"name": "TSRank", "arity": 1, "kind": "rolling", "desc": "Alpha158 RANK：当前值窗口内分位（越大越高，修正旧 Rank 方向）【新】", "enabled": True},
    {"name": "IdxMax", "arity": 1, "kind": "rolling", "desc": "Qlib IdxMax：距最高点天数(0..N-1)，配 /N 得 IMAX【新】", "enabled": True},
    {"name": "IdxMin", "arity": 1, "kind": "rolling", "desc": "Qlib IdxMin：距最低点天数(0..N-1)，配 /N 得 IMIN【新】", "enabled": True},
]

FEATURES: List[Dict[str, Any]] = [
    {"name": "$open", "key": "open", "desc": "开盘价"},
    {"name": "$close", "key": "close", "desc": "收盘价"},
    {"name": "$high", "key": "high", "desc": "最高价"},
    {"name": "$low", "key": "low", "desc": "最低价"},
    {"name": "$volume", "key": "volume", "desc": "成交量"},
    {"name": "$vwap", "key": "vwap", "desc": "成交量加权均价"},
    # 本轮新增（均可由 OHLCV 派生，缺列时自动回退）
    {"name": "$amount", "key": "amount", "desc": "成交额 close×volume【新】"},
    {"name": "$return", "key": "return", "desc": "日收益率 pct_change【新】"},
    {"name": "$turnover_rate", "key": "turnover_rate", "desc": "换手率(量比代理)【新】"},
    {"name": "$adj_close", "key": "adj_close", "desc": "复权收盘价(缺列回退close)【新】"},
    # 真实波幅 TR：无窗口点级派生，ATR(N) = Mean/Ema($tr,N) 由滚动算子按前端指定窗口组合
    {"name": "$tr", "key": "tr", "desc": "真实波幅 max(H-L,|H-C₋₁|,|L-C₋₁|)，配 Mean/Ema 得任意窗口 ATR【新】"},
]

DELTA_TIMES = [1, 5, 10, 20, 40]
CONSTANTS = [-30.0, -10.0, -5.0, -2.0, -1.0, -0.5, 0.0, 1e-12, 0.01, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0]

# 全局配置改为从持久化层动态读取：前端可编辑并真实影响训练子进程
GLOBAL_CONFIG = schema_for_catalog()

POOL_TYPES = [
    {"key": "MseAlphaPool", "name": "MSE 因子池", "desc": "用组合 IC 的 MSE 作为优化目标（RL 默认）"},
    {"key": "MeanStdAlphaPool", "name": "均值-标准差因子池", "desc": "用标准化组合收益作为优化目标"},
]

# 策略网络选项（"换脑子"）：lstm / transformer / decoder
POLICY_OPTIONS = [
    {"value": "lstm", "label": "LSTM（默认，快而稳）"},
    {"value": "transformer", "label": "Transformer 编码器（注意力，已专项提速）"},
    {"value": "decoder", "label": "Transformer 解码器式（已专项提速，可对比实验）"},
]

# RL 方法共用的因子池参数（不同「换脑子」策略网络共享；MeanStdAlphaPool 可选）
POOL_PARAMS = [
    {"key": "pool_type", "label": "因子池类型", "type": "select",
     "options": ["mse", "mean_std"],
     "option_labels": {"mse": "MSE（均方误差目标，默认）", "mean_std": "Mean-Std（ICIR/LCB 目标）"},
     "default": "mse",
     "desc": "MseAlphaPool 或 MeanStdAlphaPool（后者优化 ICIR，需更长训练）。"},
    {"key": "l1_alpha", "label": "L1 正则系数", "type": "float",
     "default": 0.005, "min": 0, "max": 0.1, "step": 0.001,
     "desc": "因子权重 L1 正则，抑制过拟合；设为 0 时走更快的最小二乘解。"},
]

# RL 方法（含多种「换脑子」策略网络）共用的网络参数。showWhen 控制前端条件显示：
# n_head / d_ffn 仅在非 lstm 时显示。
NETWORK_PARAMS = [
    {"key": "policy", "label": "策略网络(换脑子)", "type": "select",
     "options": [o["value"] for o in POLICY_OPTIONS],
     "option_labels": {o["value"]: o["label"] for o in POLICY_OPTIONS},
     "default": "lstm",
     "desc": "替换 PPO 的特征提取网络；动作屏蔽/因子池/PPO 逻辑完全不变。transformer/decoder 更吃数据和算力。"},
    {"key": "n_layers", "label": "网络层数", "type": "int",
     "default": 2, "min": 1, "max": 8, "step": 1,
     "desc": "LSTM/Transformer 堆叠层数。层数越多表达力越强但越慢。"},
    {"key": "d_model", "label": "隐藏维度 d_model", "type": "int",
     "default": 128, "min": 16, "max": 512, "step": 16,
     "desc": "token 嵌入与隐藏层维度。选 transformer/decoder 时须能被 n_head 整除。"},
    {"key": "n_head", "label": "注意力头数", "type": "int",
     "default": 4, "min": 1, "max": 16, "step": 1,
     "showWhen": {"policy": ["transformer", "decoder"]},
     "desc": "仅 transformer/decoder 使用；d_model 必须能被它整除。"},
    {"key": "d_ffn", "label": "前馈层维度 d_ffn", "type": "int",
     "default": 256, "min": 32, "max": 2048, "step": 32,
     "showWhen": {"policy": ["transformer", "decoder"]},
     "desc": "仅 transformer/decoder 使用；Transformer 前馈网络的隐藏维度。"},
    {"key": "dropout", "label": "Dropout", "type": "float",
     "default": 0.1, "min": 0, "max": 0.5, "step": 0.05,
     "desc": "随机失活比例，抑制过拟合；层数=1 时 LSTM 会忽略该值。"},
    {"key": "pool_mode", "label": "序列池化模式", "type": "select",
     "default": "masked", "options": ["masked", "mean"],
     "option_labels": {"masked": "Masked（默认，只对有效token池化+裁剪提速）",
                       "mean": "Mean（旧行为，A/B 对比用）"},
     "showWhen": {"policy": ["transformer", "decoder"]},
     "desc": "仅 transformer/decoder：masked 只对非 padding 位置求平均，修复 padding 稀释信号并配合序列裁剪提速；mean 保留旧行为供对比。"},
]

# PPO 优化器超参（原来在 train.py / rl.py 中写死，现全部可调）
PPO_PARAMS = [
    {"key": "gamma", "label": "折扣因子 gamma", "type": "float",
     "default": 1.0, "min": 0.5, "max": 1.0, "step": 0.01,
     "desc": "奖励折扣；因子挖掘通常设 1.0（重视长期 IC）。"},
    {"key": "ent_coef", "label": "熵正则系数", "type": "float",
     "default": 0.01, "min": 0.0, "max": 0.1, "step": 0.005,
     "desc": "越大越鼓励探索；过大动作会趋于随机。"},
    {"key": "batch_size", "label": "PPO 批大小", "type": "int",
     "default": 128, "min": 16, "max": 1024, "step": 16,
     "desc": "每次策略更新的样本批大小。"},
    {"key": "torch_threads", "label": "PyTorch 线程数", "type": "int",
     "default": 4, "min": 0, "max": 16, "step": 1,
     "desc": "RL 训练 intra-op 线程上限。0=不干预(用默认)。实测 4 最优；设太大(如8)会因线程超订反而变慢约 3 倍。"},
    {"key": "save_freq", "label": "模型保存间隔", "type": "int",
     "default": 1, "min": 1, "max": 50, "step": 1,
     "desc": "每 N 个 rollout 存一次完整 PPO 模型；调大可减少长训练磁盘 I/O。轻量因子池 JSON 始终每次都存。"},
]

# 训练方法的数据窗口参数（原来写死 max_backtrack_days=60 / ic_lower_bound=None）
TRAIN_EVAL_PARAMS = [
    {"key": "max_backtrack_days", "label": "数据回看天数", "type": "int",
     "default": 60, "min": 20, "max": 120, "step": 5,
     "desc": "计算滚动因子时额外向前取的天数，避免开头 NaN。"},
    {"key": "ic_lower_bound", "label": "入池 IC 下界", "type": "float",
     "default": 0.0, "min": 0.0, "max": 0.5, "step": 0.01,
     "desc": "因子进入池的最低 IC；0 表示不设下限。"},
]

# 表达式实验室的评价口径参数（evaluate 端点用，原来写死 period=20）
EVAL_PARAMS = [
    {"key": "ic_period", "label": "IC 平滑周期", "type": "int",
     "default": 20, "min": 1, "max": 120, "step": 1,
     "desc": "计算 ICIR 与滚动 IC 曲线时的滑动窗口。"},
    {"key": "max_backtrack_days", "label": "数据回看天数", "type": "int",
     "default": 60, "min": 20, "max": 120, "step": 5,
     "desc": "计算滚动因子时额外向前取的天数，避免开头 NaN。"},
]

# 输出路径
OUTPUT_PARAMS = [
    {"key": "save_dir", "label": "输出目录", "type": "str",
     "default": "./out/single_asset", "desc": "因子池与 checkpoint 保存目录。"},
]

# ---------------------------------------------------------------------------
# 公共参数：全部 5 种方法（3 挖掘 RL/GP/LLM + 2 基线 Alpha158+LGBM/Naive）均可 single/cross 双口径
# 数据统一走 CSV/Parquet，评价统一走时序/横截面 IC（Naive 恒定信号 IC=0，用收益/回撤对照）
# ---------------------------------------------------------------------------
# 双口径公共参数：挖掘方法共享（single=单标的时序IC / cross=横截面面板IC）
MODE_PARAMS = [
    {"key": "mode", "label": "评价口径", "type": "select",
     "default": "single", "options": ["single", "cross"],
     "option_labels": {"single": "单标的（时序 IC，N=1）", "cross": "横截面（long 面板，N>1）"},
     "desc": "single=一条 OHLCV 时间序列；cross=long 面板 CSV(date,instrument,open,high,low,close,volume)"},
    {"key": "min_stocks", "label": "最少有效标的数", "type": "int",
     "default": 5, "min": 2, "max": 200, "step": 1,
     "showWhen": {"mode": ["cross"]},
     "desc": "横截面模式：每日参与 IC 计算的最少有效标的数，不足则跳过该日"},
]

SINGLE_ASSET_CORE = MODE_PARAMS + [
    {"key": "data", "label": "数据文件", "type": "datafile", "default": "", "required": True,
     "desc": "single=CSV/Parquet/Feather(OHLCV)；cross=long 面板 CSV(date,instrument,open,high,low,close,volume)；留空用示例数据"},
    {"key": "target_horizon", "label": "预测周期(根K线)", "type": "int",
     "default": 5, "min": 1, "max": 60, "step": 1,
     "desc": "未来 N 根 K 线收益作为时序 IC 的目标；日线5≈1周"},
    {"key": "pool_capacity", "label": "因子池容量", "type": "int",
     "default": 10, "min": 2, "max": 100, "step": 1,
     "desc": "最多保留多少条因子"},
    {"key": "steps", "label": "搜索步数", "type": "int",
     "default": 2000, "min": 100, "max": 200000, "step": 100,
     "desc": "搜索迭代步数；GP 为代数×种群，越大越充分但越慢"},
    {"key": "device", "label": "计算设备", "type": "select",
     "default": "cpu", "options": ["cpu", "cuda", "cuda:0"], "desc": "torch 设备"},
    {"key": "train_end", "label": "训练截止日", "type": "str",
     "default": "", "desc": "按时间切分训练集；留空自动取前 80%"},
    {"key": "oos_start", "label": "样本外起始日", "type": "str",
     "default": "", "desc": "样本外起点；留空自动取后 20%"},
    {"key": "seed", "label": "随机种子", "type": "int",
     "default": 0, "min": 0, "max": 99999, "step": 1, "desc": "固定随机性便于复现"},
    {"key": "pool_type", "label": "因子池类型", "type": "select",
     "options": ["mse", "mean_std"],
     "option_labels": {"mse": "MSE(默认)", "mean_std": "Mean-Std(ICIR 目标)"},
     "default": "mse", "desc": "MseAlphaPool 或 MeanStdAlphaPool"},
    {"key": "ic_lower_bound", "label": "入池 IC 下界", "type": "float",
     "default": 0.0, "min": 0.0, "max": 0.5, "step": 0.01, "desc": "因子入池的最低 IC；0 表示不设下限"},
    {"key": "max_backtrack_days", "label": "数据回看天数", "type": "int",
     "default": 60, "min": 20, "max": 120, "step": 5,
     "desc": "计算滚动因子时额外向前取的天数，避免开头 NaN"},
    {"key": "rank_ic", "label": "用 Rank IC 评价", "type": "bool", "default": False,
     "desc": "以 Spearman 秩相关取代 Pearson 作为入池口径（更稳健）"},
]

# LLM 方法的 API 配置（可选；不填则用内置启发式提案器）
LLM_API_PARAMS = [
    {"key": "llm_api_base", "label": "LLM API 地址", "type": "str", "default": "",
     "desc": "OpenAI 兼容 /chat/completions 的 base URL；留空用内置启发式生成器"},
    {"key": "llm_api_key", "label": "LLM API Key", "type": "str", "default": "", "sensitive": True,
     "desc": "API 密钥（通过环境变量安全注入）；留空用内置启发式生成器（无需外网）"},
    {"key": "llm_model", "label": "LLM 模型名", "type": "str", "default": "gpt-3.5-turbo",
     "desc": "调用的模型名称"},
]


# ---------------------------------------------------------------------------
# 2. 训练方法及其全部参数。每个参数:
#    key,label,type(int/float/bool/str/select),default,description, [options/min/max/step]
# ---------------------------------------------------------------------------
METHODS: List[Dict[str, Any]] = [
    {
        "key": "single_asset_rl",
        "name": "强化学习 RL (推荐)",
        "tag": "single_asset",
        "category": "mining",
        "color": "#2563eb",
        "desc": "MaskablePPO 交互式构造因子，支持换脑子(LSTM/Transformer/Decoder)。Transformer/Decoder 已做 padding 裁剪+masked 池化专项提速。single=单标的时序IC；cross=long 面板横截面IC。无需 Qlib。",
        "entry": "single_asset.train.run",
        "params": MODE_PARAMS + [
            {"key": "data", "label": "数据文件", "type": "datafile", "default": "", "required": True, "desc": "single=CSV/Parquet/Feather(OHLCV)；cross=long 面板 CSV(date,instrument,open,high,low,close,volume)"},
            {"key": "target_horizon", "label": "预测周期(根K线)", "type": "int", "default": 5, "min": 1, "max": 60, "step": 1, "desc": "未来 N 根K线收益；日线5≈1周"},
            {"key": "pool_capacity", "label": "因子池容量", "type": "int", "default": 10, "min": 2, "max": 100, "step": 1, "desc": "最多保留多少条因子"},
            {"key": "steps", "label": "训练步数", "type": "int", "default": 100000, "min": 1000, "max": 1000000, "step": 1000, "desc": "PPO 总迭代步数"},
            {"key": "device", "label": "计算设备", "type": "select", "default": "cpu", "options": ["cpu", "cuda", "cuda:0"], "desc": "ytorch 设备"},
            {"key": "train_end", "label": "训练截止日", "type": "str", "default": "2023-12-31", "desc": "按时间切分训练集"},
            {"key": "oos_start", "label": "样本外起始日", "type": "str", "default": "2024-01-01", "desc": "训练/样本外严格时间隔离"},
            {"key": "seed", "label": "随机种子", "type": "int", "default": 0, "min": 0, "max": 99999, "step": 1, "desc": "固定随机性便于复现"},
        ] + NETWORK_PARAMS + POOL_PARAMS + PPO_PARAMS + TRAIN_EVAL_PARAMS + OUTPUT_PARAMS,
    },
    {
        "key": "llm_only",
        "name": "纯 LLM 迭代",
        "tag": "llm",
        "category": "mining",
        "color": "#0891b2",
        "desc": "靠 LLM 迭代生成/改写因子。配置 API 走真实大模型，不配置则用内置启发式提案器(无需外网)。single=单标的时序IC；cross=横截面IC。",
        "entry": "single_asset.all_methods --method llm",
        "params": SINGLE_ASSET_CORE + [
            {"key": "n_updates", "label": "迭代轮数", "type": "int", "default": 20, "min": 1, "max": 200, "step": 1, "desc": "运行 N 轮生成/改写"},
            {"key": "n_replace", "label": "每轮提案数", "type": "int", "default": 3, "min": 1, "max": 20, "step": 1, "desc": "每轮生成/改写的候选数"},
        ] + LLM_API_PARAMS,
    },
    {
        "key": "gp",
        "name": "遗传规划 GP (官方 gplearn)",
        "tag": "gp",
        "category": "mining",
        "color": "#ea580c",
        "desc": "用官方 gplearn SymbolicRegressor 做符号回归搜索：预计算时序特征列→官方进化(pearson=IC/spearman=RankIC)→表达式树翻译回 AlphaGen 因子入池。single=单标的时序IC；cross=横截面IC。不再使用自研 GP 循环。",
        "entry": "single_asset.all_methods --method gp",
        "params": SINGLE_ASSET_CORE + [
            {"key": "population_size", "label": "种群规模", "type": "int", "default": 100, "min": 20, "max": 2000, "step": 20, "desc": "gplearn 每代个体数；steps/种群规模=进化代数"},
            {"key": "tournament_size", "label": "锦标赛规模", "type": "int", "default": 20, "min": 2, "max": 200, "step": 1, "desc": "gplearn 锦标赛选择的参赛个体数"},
            {"key": "init_depth_min", "label": "初始深度下限", "type": "int", "default": 1, "min": 1, "max": 10, "step": 1, "desc": "表达式树初始深度下限"},
            {"key": "init_depth_max", "label": "初始深度上限", "type": "int", "default": 3, "min": 2, "max": 15, "step": 1, "desc": "表达式树初始深度上限"},
            {"key": "p_crossover", "label": "交叉概率", "type": "float", "default": 0.7, "min": 0, "max": 1, "step": 0.05, "desc": "gplearn 交叉算子概率"},
            {"key": "p_subtree_mutation", "label": "子树变异概率", "type": "float", "default": 0.1, "min": 0, "max": 1, "step": 0.05, "desc": "gplearn 子树变异概率"},
            {"key": "p_hoist_mutation", "label": "提升变异概率", "type": "float", "default": 0.1, "min": 0, "max": 1, "step": 0.05, "desc": "gplearn hoist 变异概率"},
            {"key": "p_point_mutation", "label": "点变异概率", "type": "float", "default": 0.1, "min": 0, "max": 1, "step": 0.05, "desc": "gplearn 点变异概率"},
            {"key": "p_point_replace", "label": "点替换概率", "type": "float", "default": 0.05, "min": 0, "max": 1, "step": 0.01, "desc": "gplearn 点变异时单节点替换概率"},
            {"key": "parsimony_coefficient", "label": "简洁系数", "type": "float", "default": 0.001, "min": 0, "max": 0.1, "step": 0.001, "desc": "惩罚复杂表达式，抑制 bloat"},
            {"key": "feature_windows", "label": "特征窗口", "type": "str", "default": "5,10,20,30,60", "desc": "预计算时序特征(Ref/Mean/Std/Delta)的窗口列表，逗号分隔"},
        ],
    },
    {
        "key": "alpha158_lgbm",
        "name": "Alpha158 + LightGBM 基线",
        "tag": "alpha158_lgbm",
        "category": "baseline",
        "color": "#c2410c",
        "desc": "★ 强监督学习基线：用 Alpha158 的 158 个因子作特征训练 LightGBM 预测未来收益，样本外 IC 可直接与因子挖掘对比——用来检验『挖出的因子能否超过机器学习的手工因子基线』。single=时序口径，cross=横截面口径。",
        "entry": "single_asset.alpha158_lgbm",
        "params": [
            {"key": "mode", "label": "评价口径", "type": "select",
             "default": "single", "options": ["single", "cross"],
             "option_labels": {"single": "单标的（时序 IC）", "cross": "横截面（long 面板）"},
             "desc": "single=一条 OHLCV 时间序列；cross=long 面板(date,instrument,open,high,low,close,volume)"},
            {"key": "data", "label": "数据文件", "type": "datafile", "default": "", "required": True,
             "desc": "单标的 CSV/Parquet；横截面 long 面板 CSV"},
            {"key": "target_horizon", "label": "预测周期(根K线)", "type": "int", "default": 5, "min": 1, "max": 60, "step": 1,
             "desc": "标签 = 未来 N 根K线收益 close[t+h]/close[t]-1；与挖掘方法一致"},
            {"key": "train_end", "label": "训练截止日", "type": "str", "default": "", "desc": "按时间切分训练集；留空自动取前 80%"},
            {"key": "oos_start", "label": "样本外起始日", "type": "str", "default": "", "desc": "样本外起点；与训练区间留 h 天 gap 防标签泄漏"},
            {"key": "rank_ic", "label": "用 Rank IC 评价", "type": "bool", "default": False, "desc": "以 Spearman 取代 Pearson 作为 IC 口径"},
            {"key": "max_backtrack_days", "label": "数据回看天数", "type": "int", "default": 60, "min": 20, "max": 120, "step": 5, "desc": "单标的模式：跳过因子未成熟的前 N 天"},
            {"key": "ic_period", "label": "ICIR 分段窗口", "type": "int", "default": 20, "min": 5, "max": 120, "step": 1, "desc": "单标的模式：分段算 IC 序列的窗口长度"},
            {"key": "min_stocks", "label": "最少有效标的数", "type": "int", "default": 5, "min": 2, "max": 100, "step": 1, "desc": "横截面模式：每日参与 IC 计算的最少标的数"},
            # ---- LightGBM 超参（全部真实传入训练）----
            {"key": "num_leaves", "label": "叶子数 num_leaves", "type": "int", "default": 31, "min": 3, "max": 511, "step": 1, "desc": "单棵树最大叶子数；越大越强也越易过拟合"},
            {"key": "learning_rate", "label": "学习率", "type": "float", "default": 0.05, "min": 0.001, "max": 0.3, "step": 0.005, "desc": "梯度下降步长"},
            {"key": "n_estimators", "label": "树数量", "type": "int", "default": 200, "min": 20, "max": 2000, "step": 20, "desc": " boosting 迭代轮数（树棵数）"},
            {"key": "max_depth", "label": "最大深度", "type": "int", "default": -1, "min": -1, "max": 30, "step": 1, "desc": "树最大深度；-1 表示不限制"},
            {"key": "min_child_samples", "label": "叶最小样本数", "type": "int", "default": 20, "min": 1, "max": 500, "step": 5, "desc": "叶子节点最少样本数，抑制过拟合"},
            {"key": "subsample", "label": "行采样比例", "type": "float", "default": 1.0, "min": 0.1, "max": 1.0, "step": 0.05, "desc": "每棵树随机采样的行比例"},
            {"key": "colsample_bytree", "label": "列采样比例", "type": "float", "default": 1.0, "min": 0.1, "max": 1.0, "step": 0.05, "desc": "每棵树随机采样的特征比例"},
            {"key": "reg_lambda", "label": "L2 正则", "type": "float", "default": 0.0, "min": 0.0, "max": 100.0, "step": 0.5, "desc": "权重 L2 正则系数"},
            {"key": "reg_alpha", "label": "L1 正则", "type": "float", "default": 0.0, "min": 0.0, "max": 100.0, "step": 0.5, "desc": "权重 L1 正则系数"},
            {"key": "random_state", "label": "随机种子", "type": "int", "default": 0, "min": 0, "max": 99999, "step": 1, "desc": "固定随机性便于复现"},
            {"key": "save_dir", "label": "输出目录", "type": "str", "default": "./out/single_asset", "desc": "结果 JSON 保存目录"},
        ],
    },
    {
        "key": "naive",
        "name": "买入持有 Naive 基线",
        "tag": "naive",
        "category": "baseline",
        "color": "#64748b",
        "desc": "★ 最朴素的对照基线：在样本外起点买入并一直持有到期末，全程不预测、不调仓、不择时。用累计收益/年化收益/夏普/最大回撤衡量；因信号恒定，其 IC 恒为 0，仅代表『什么都不做也能拿到多少』的下限。用来检验挖掘方法是否真的跑赢买入不动。single=单标的买入持有；cross=long 面板在首个 OOS 日等权买入全部标的后持有。",
        "entry": "single_asset.naive_baseline",
        "params": [
            {"key": "mode", "label": "评价口径", "type": "select",
             "default": "single", "options": ["single", "cross"],
             "option_labels": {"single": "单标的（买入持有）", "cross": "横截面（等权持有全标的）"},
             "desc": "single=一条 OHLCV；cross=long 面板(date,instrument,OHLCV)，首个 OOS 日等权买入全部标的"},
            {"key": "data", "label": "数据文件", "type": "datafile", "default": "", "required": True,
             "desc": "单标的 CSV/Parquet；横截面 long 面板 CSV"},
            {"key": "target_horizon", "label": "持有观察期(根K线)", "type": "int", "default": 5, "min": 1, "max": 60, "step": 1,
             "desc": "切分 gap 天数，与挖掘方法保持同样的时间隔离；不改变『一直持有』语义"},
            {"key": "train_end", "label": "训练截止日", "type": "str", "default": "", "desc": "按时间切分训练/样本外；留空自动取前 80%"},
            {"key": "oos_start", "label": "样本外起始日", "type": "str", "default": "", "desc": "买入起点；与训练区间留出 h 天 gap 防未来信息泄漏"},
            {"key": "save_dir", "label": "输出目录", "type": "str", "default": "./out/single_asset", "desc": "结果 JSON 保存目录"},
        ],
    },
]

# ---------------------------------------------------------------------------
# 3. 单标的择时回测参数（/api/backtest/run 真实消费的字段）
# 说明：Web 回测是「单标的择时」引擎，只消费下面 4 个字段，不暴露任何
#       无后端消费的假控件。（原实验性多股票回测脚本已在源码精简中删除。）
# ---------------------------------------------------------------------------
BACKTEST_PARAMS = [
    {"key": "open_cost", "label": "买入费率", "type": "float", "default": 0.0015, "min": 0, "max": 0.05, "step": 0.0001, "desc": "开仓成本（按换手计入净收益）"},
    {"key": "close_cost", "label": "卖出费率", "type": "float", "default": 0.0015, "min": 0, "max": 0.05, "step": 0.0001, "desc": "平仓成本（按换手计入净收益）"},
    {"key": "z_clip", "label": "信号截断", "type": "float", "default": 3.0, "min": 1.0, "max": 6.0, "step": 0.5, "desc": "单标的择时：z-score 截断阈值，再经 tanh 映射为仓位"},
    {"key": "ann", "label": "年化交易日", "type": "int", "default": 252, "min": 52, "max": 365, "step": 1, "desc": "年化夏普/收益所用交易日数；加密可设 365"},
]

# 数据生成参数（几何布朗运动，原来写死；现前端可调）
DATA_GEN_PARAMS = [
    {"key": "filename", "label": "文件名", "type": "str", "default": "my_data"},
    {"key": "n_days", "label": "天数", "type": "int", "default": 1200, "min": 100, "max": 10000, "step": 100},
    {"key": "fmt", "label": "格式", "type": "select", "default": "csv", "options": ["csv", "parquet"]},
    {"key": "seed", "label": "随机种子", "type": "int", "default": 42, "min": 0, "max": 99999, "step": 1},
    {"key": "start", "label": "起始日期", "type": "str", "default": "2018-01-01"},
    {"key": "drift", "label": "日漂移 μ", "type": "float", "default": 0.0003, "min": -0.01, "max": 0.01, "step": 0.0001, "desc": "几何布朗运动日收益率均值"},
    {"key": "volatility", "label": "日波动 σ", "type": "float", "default": 0.015, "min": 0.001, "max": 0.1, "step": 0.001, "desc": "几何布朗运动日收益率标准差"},
    {"key": "start_price", "label": "起始价", "type": "float", "default": 10.0, "min": 1, "max": 10000, "step": 1},
    {"key": "open_noise", "label": "开盘噪声", "type": "float", "default": 0.004, "min": 0, "max": 0.05, "step": 0.001},
    {"key": "hl_noise", "label": "高低影噪声", "type": "float", "default": 0.006, "min": 0, "max": 0.05, "step": 0.001},
    {"key": "volume_mu", "label": "成交量对数均值", "type": "float", "default": 14.0, "min": 1, "max": 25, "step": 0.5},
    {"key": "volume_sigma", "label": "成交量对数标准差", "type": "float", "default": 0.5, "min": 0.05, "max": 2, "step": 0.05},
]

# 同花顺 fuyao 历史 K 线拉取参数（数据管理页动态渲染；sensitive 字段前端走 password 输入）
FUYAO_FETCH_PARAMS = [
    {"key": "thscode", "label": "标的 thscode", "type": "str", "default": "600519.SH",
     "desc": "同花顺代码，如 600519.SH；可用下方标的检索获取"},
    {"key": "api_key", "label": "API Key（必填）", "type": "str", "default": "",
     "sensitive": True, "desc": "由前端本次传入，后端不读取任何环境变量；仅本次请求使用，不保存"},
    {"key": "start", "label": "起始日期", "type": "str", "default": "2018-01-01"},
    {"key": "end", "label": "结束日期", "type": "str", "default": "",
     "desc": "留空=今天；单只历史 K 线窗口最长 10 年"},
    {"key": "adjust", "label": "复权方式", "type": "select", "default": "forward",
     "options": ["forward", "backward", "none"],
     "option_labels": {"forward": "前复权", "backward": "后复权", "none": "不复权"}},
    {"key": "interval", "label": "K 线周期", "type": "select", "default": "1d",
     "options": ["1d", "1w", "1mo"],
     "option_labels": {"1d": "日线", "1w": "周线", "1mo": "月线"}},
    {"key": "filename", "label": "保存文件名", "type": "str", "default": "fuyao_data.csv"},
    {"key": "fmt", "label": "格式", "type": "select", "default": "csv", "options": ["csv", "parquet"]},
]

# ---------------------------------------------------------------------------
# 4. 表达式示例（可一键载入工作台）
# ---------------------------------------------------------------------------
EXPRESSION_PRESETS = [
    {"name": "动量 (20日收益)", "expr": "Sub(Div(Ref($close,20),$close),1)"},
    {"name": "反转 (5日)", "expr": "Sub(Div(Ref($close,5),$close),1)"},
    {"name": "成交量突变", "expr": "Div($volume,Mean($volume,20))"},
    {"name": "波动率", "expr": "Std($close,20)"},
    {"name": "价量相关性", "expr": "Corr($close,$volume,20)"},
    {"name": "均线偏离", "expr": "Sub(Div($close,Mean($close,10)),1)"},
    {"name": "EMA 动量", "expr": "Sub(Div(EMA($close,10),EMA($close,30)),1)"},
    {"name": "振幅", "expr": "Div(Sub($high,$low),$close)"},
    # ATR 系列：$tr 是点级真实波幅，窗口由滚动算子 N 前端自由指定（非焊死数据列）
    {"name": "ATR-14 (真实波幅均值)", "expr": "Mean($tr,14)"},
    {"name": "ATR-EMA-14", "expr": "Ema($tr,14)"},
    {"name": "波动率调整动量", "expr": "Div(Sub($close,Ref($close,20)),Mean($tr,20))"},
]

# Alpha158 全量因子：由官方公式派生出的 AlphaGen 前缀表达式，
# 前端「示例」Tab 自动渲染为可一键载入的 158 条预设。
EXPRESSION_PRESETS += [
    {"name": f"Alpha158 · {name}", "expr": expr}
    for name, expr in alpha158_expressions().items()
]

CATALOG = {
    "operators": OPERATORS,
    "features": FEATURES,
    "delta_times": DELTA_TIMES,
    "constants": CONSTANTS,
    "global_config": GLOBAL_CONFIG,
    "pool_types": POOL_TYPES,
    "policy_options": POLICY_OPTIONS,
    "methods": METHODS,
    "backtest_params": BACKTEST_PARAMS,
    "data_gen_params": DATA_GEN_PARAMS,
    "fuyao_fetch_params": FUYAO_FETCH_PARAMS,
    "evaluate_params": EVAL_PARAMS,
    "expression_presets": EXPRESSION_PRESETS,
    "project": {
        "name": "AlphaGen Studio",
        "repo": "https://github.com/HIT-FinD-Lab/AlphaGen",
        "fork": "https://github.com/huyonghao/alphagen",
        "paper": "KDD 2023 / HARLA 2026",
    },
}
