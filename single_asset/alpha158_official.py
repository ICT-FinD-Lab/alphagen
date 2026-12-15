"""
Alpha158 官方公式定义（单一真相源）。

本文件把微软 Qlib 官方 `qlib.contrib.data.loader.Alpha158DL.get_feature_config()`
返回的表达式逐字落为常量，作为本项目 `alpha158.compute_alpha158()` 的公式权威
来源与契约测试基准。

为什么不直接 `import qlib`：
    1. 官方 pyqlib 的 Alpha158 handler 强依赖 `qlib.init()` + `.bin` 数据格式 +
       instruments 股票池；本项目主链路是 CSV/Parquet + single/cross 双口径，
       数据栈不同，直接调用官方 handler 会破坏单标的口径与自定义数据导入。
    2. 此前环境安装的 `qlib` 实为冒牌包（Q-Engineering/qlib 0.0.2.dev20），
       没有 `qlib.contrib`；该包及其依赖的实验脚本已在源码精简中彻底移除。
    因此采用「官方公式常量 + pandas 计算引擎」的组合：公式定义来自官方源码，
    计算适配本项目数据栈，二者由 test_alpha158_official.py 契约测试锁定一致，
    整个主链路对 qlib 零运行时依赖。

来源：https://github.com/microsoft/qlib/blob/main/qlib/contrib/data/loader.py
"""
from __future__ import annotations

# Qlib 官方默认滚动窗口
QLIB_WINDOWS = [5, 10, 20, 30, 60]
QIBL_EPS = 1e-12

# K 线形态因子（9 个）：官方 Qlib 表达式字符串
KBAR_FORMULAS: dict[str, str] = {
    "KMID": "($close-$open)/$open",
    "KLEN": "($high-$low)/$open",
    "KMID2": "($close-$open)/($high-$low+1e-12)",
    "KUP": "($high-Greater($open,$close))/$open",
    "KUP2": "($high-Greater($open,$close))/($high-$low+1e-12)",
    "KLOW": "(Less($open,$close)-$low)/$open",
    "KLOW2": "(Less($open,$close)-$low)/($high-$low+1e-12)",
    "KSFT": "(2*$close-$high-$low)/$open",
    "KSFT2": "(2*$close-$high-$low)/($high-$low+1e-12)",
}

# 价格因子（4 个，窗口 0）
PRICE_FORMULAS: dict[str, str] = {
    "OPEN0": "$open/$close",
    "HIGH0": "$high/$close",
    "LOW0": "$low/$close",
    "VWAP0": "$vwap/$close",
}

# 滚动因子（29 类 × 每窗口）：模板中 {d} 为窗口，官方表达式字符串。
# 占位符 {d} 由 expand_rolling_formulas(d) 填充。
ROLLING_TEMPLATES: dict[str, str] = {
    "ROC": "Ref($close, {d})/$close",
    "MA": "Mean($close, {d})/$close",
    "STD": "Std($close, {d})/$close",
    "BETA": "Slope($close, {d})/$close",
    "RSQR": "Rsquare($close, {d})",
    "RESI": "Resi($close, {d})/$close",
    "MAX": "Max($high, {d})/$close",
    "MIN": "Min($low, {d})/$close",
    "QTLU": "Quantile($close, {d}, 0.8)/$close",
    "QTLD": "Quantile($close, {d}, 0.2)/$close",
    "RANK": "Rank($close, {d})",
    "RSV": "($close-Min($low, {d}))/(Max($high, {d})-Min($low, {d})+1e-12)",
    "IMAX": "IdxMax($high, {d})/{d}",
    "IMIN": "IdxMin($low, {d})/{d}",
    "IMXD": "(IdxMax($high, {d})-IdxMin($low, {d}))/{d}",
    "CORR": "Corr($close, Log($volume+1), {d})",
    "CORD": "Corr($close/Ref($close,1), Log($volume/Ref($volume, 1)+1), {d})",
    "CNTP": "Mean($close>Ref($close, 1), {d})",
    "CNTN": "Mean($close<Ref($close, 1), {d})",
    "CNTD": "Mean($close>Ref($close, 1), {d})-Mean($close<Ref($close, 1), {d})",
    "SUMP": "Sum(Greater($close-Ref($close, 1), 0), {d})/(Sum(Abs($close-Ref($close, 1)), {d})+1e-12)",
    "SUMN": "Sum(Greater(Ref($close, 1)-$close, 0), {d})/(Sum(Abs($close-Ref($close, 1)), {d})+1e-12)",
    "SUMD": "(Sum(Greater($close-Ref($close, 1), 0), {d})-Sum(Greater(Ref($close, 1)-$close, 0), {d}))/(Sum(Abs($close-Ref($close, 1)), {d})+1e-12)",
    "VMA": "Mean($volume, {d})/($volume+1e-12)",
    "VSTD": "Std($volume, {d})/($volume+1e-12)",
    "WVMA": "Std(Abs($close/Ref($close, 1)-1)*$volume, {d})/(Mean(Abs($close/Ref($close, 1)-1)*$volume, {d})+1e-12)",
    "VSUMP": "Sum(Greater($volume-Ref($volume, 1), 0), {d})/(Sum(Abs($volume-Ref($volume, 1)), {d})+1e-12)",
    "VSUMN": "Sum(Greater(Ref($volume, 1)-$volume, 0), {d})/(Sum(Abs($volume-Ref($volume, 1)), {d})+1e-12)",
    "VSUMD": "(Sum(Greater($volume-Ref($volume, 1), 0), {d})-Sum(Greater(Ref($volume, 1)-$volume, 0), {d}))/(Sum(Abs($volume-Ref($volume, 1)), {d})+1e-12)",
}


def official_factor_names(windows: list[int] | None = None) -> list[str]:
    """返回官方 Alpha158 的全部因子名（顺序：K线 → 价格 → 每窗口滚动）。"""
    ws = list(windows) if windows else QLIB_WINDOWS
    names = list(KBAR_FORMULAS) + list(PRICE_FORMULAS)
    for d in ws:
        for key in ROLLING_TEMPLATES:
            names.append(f"{key}{d}")
    return names


def expand_rolling_formulas(windows: list[int] | None = None) -> dict[str, str]:
    """把滚动模板按窗口展开为 {官方因子名: 官方表达式}。"""
    ws = list(windows) if windows else QLIB_WINDOWS
    out: dict[str, str] = {}
    for d in ws:
        for key, tmpl in ROLLING_TEMPLATES.items():
            out[f"{key}{d}"] = tmpl.format(d=d)
    return out


# ---------------------------------------------------------------------------
# AlphaGen 可解析表达式（与上面的 Qlib 官方表达式一一对应）
# ---------------------------------------------------------------------------
# 官方表达式里的 `Slope/Quantile/IdxMax/IdxMin/Rank` 与 infix `+,-,>` 无法被
# AlphaGen 的前缀 DSL 直接解析，因此这里给出「语义等价的前缀写法」。
# 官方公式常量仍保持原样作为数值真相源；本映射只服务于表达式实验室、
# RL/GP/LLM 搜索空间和回测，不替换 pandas 计算内核。
KBAR_ALPHAGEN_FORMULAS: dict[str, str] = {
    "KMID": "Div(Sub($close,$open),$open)",
    "KLEN": "Div(Sub($high,$low),$open)",
    "KMID2": "Div(Sub($close,$open),Add(Sub($high,$low),1e-12))",
    "KUP": "Div(Sub($high,Greater($open,$close)),$open)",
    "KUP2": "Div(Sub($high,Greater($open,$close)),Add(Sub($high,$low),1e-12))",
    "KLOW": "Div(Sub(Less($open,$close),$low),$open)",
    "KLOW2": "Div(Sub(Less($open,$close),$low),Add(Sub($high,$low),1e-12))",
    "KSFT": "Div(Sub(Sub(Mul(2,$close),$high),$low),$open)",
    "KSFT2": "Div(Sub(Sub(Mul(2,$close),$high),$low),Add(Sub($high,$low),1e-12))",
}

PRICE_ALPHAGEN_FORMULAS: dict[str, str] = {
    "OPEN0": "Div($open,$close)",
    "HIGH0": "Div($high,$close)",
    "LOW0": "Div($low,$close)",
    "VWAP0": "Div($vwap,$close)",
}

# 复用子表达式，保证 29 个模板与官方定义逐项对齐（而非另写一套近似公式）。
_up = "Sub($close,Ref($close,1))"
_dn = "Sub(Ref($close,1),$close)"
_abs_d = f"Abs({_up})"
_gain = f"Greater({_up},0)"
_loss = f"Greater({_dn},0)"
_up_bool = f"Greater(Sign({_up}),0)"
_dn_bool = f"Greater(Sign({_dn}),0)"
_vup = "Sub($volume,Ref($volume,1))"
_vdn = "Sub(Ref($volume,1),$volume)"
_vabs = f"Abs({_vup})"
_vgain = f"Greater({_vup},0)"
_vloss = f"Greater({_vdn},0)"
_logv = "Log(Add($volume,1))"
_ret = "Div($close,Ref($close,1))"
_vchg = "Log(Add(Div($volume,Ref($volume,1)),1))"
_wv = f"Mul(Abs(Sub({_ret},1)),$volume)"

ROLLING_ALPHAGEN_TEMPLATES: dict[str, str] = {
    "ROC": "Div(Ref($close,{d}),$close)",
    "MA": "Div(Mean($close,{d}),$close)",
    "STD": "Div(Std($close,{d}),$close)",
    "BETA": "Div(Slope($close,{d}),$close)",
    "RSQR": "Rsquare($close,{d})",
    "RESI": "Div(Resi($close,{d}),$close)",
    "MAX": "Div(Max($high,{d}),$close)",
    "MIN": "Div(Min($low,{d}),$close)",
    "QTLU": "Div(Quantile80($close,{d}),$close)",
    "QTLD": "Div(Quantile20($close,{d}),$close)",
    "RANK": "TSRank($close,{d})",
    "RSV": "Div(Sub($close,Min($low,{d})),Add(Sub(Max($high,{d}),Min($low,{d})),1e-12))",
    "IMAX": "Div(IdxMax($high,{d}),{d})",
    "IMIN": "Div(IdxMin($low,{d}),{d})",
    "IMXD": "Div(Sub(IdxMax($high,{d}),IdxMin($low,{d})),{d})",
    "CORR": f"Corr($close,{_logv},{{d}})",
    "CORD": f"Corr({_ret},{_vchg},{{d}})",
    "CNTP": f"Mean({_up_bool},{{d}})",
    "CNTN": f"Mean({_dn_bool},{{d}})",
    "CNTD": f"Sub(Mean({_up_bool},{{d}}),Mean({_dn_bool},{{d}}))",
    "SUMP": f"Div(Sum({_gain},{{d}}),Add(Sum({_abs_d},{{d}}),1e-12))",
    "SUMN": f"Div(Sum({_loss},{{d}}),Add(Sum({_abs_d},{{d}}),1e-12))",
    "SUMD": f"Div(Sub(Sum({_gain},{{d}}),Sum({_loss},{{d}})),Add(Sum({_abs_d},{{d}}),1e-12))",
    "VMA": "Div(Mean($volume,{d}),Add($volume,1e-12))",
    "VSTD": "Div(Std($volume,{d}),Add($volume,1e-12))",
    "WVMA": f"Div(Std({_wv},{{d}}),Add(Mean({_wv},{{d}}),1e-12))",
    "VSUMP": f"Div(Sum({_vgain},{{d}}),Add(Sum({_vabs},{{d}}),1e-12))",
    "VSUMN": f"Div(Sum({_vloss},{{d}}),Add(Sum({_vabs},{{d}}),1e-12))",
    "VSUMD": f"Div(Sub(Sum({_vgain},{{d}}),Sum({_vloss},{{d}})),Add(Sum({_vabs},{{d}}),1e-12))",
}


def alpha158_expressions(windows: list[int] | None = None) -> dict[str, str]:
    """展开 158 个 Alpha158 因子为 AlphaGen 前缀表达式。

    因子名与 ``official_factor_names()`` 完全一致；`{d}` 由传入窗口填充。
    这是「每个因子都可被表达式实验室 / RL / GP / LLM / 回测直接载入」的真相源。
    """
    ws = list(windows) if windows else QLIB_WINDOWS
    out = dict(KBAR_ALPHAGEN_FORMULAS)
    out.update(PRICE_ALPHAGEN_FORMULAS)
    for d in ws:
        for key, tmpl in ROLLING_ALPHAGEN_TEMPLATES.items():
            out[f"{key}{d}"] = tmpl.format(d=d)
    return out
