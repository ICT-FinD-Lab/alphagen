"""
时序 IC 评价体系（替换原来的按天横截面 IC）。

★ 整个改造最关键的文件 ★

原版 QLibStockDataCalculator 做的是“横截面 IC”：
    每一天，把所有股票按因子值排序，看因子值与当天收益的排名相关性；
    再对时间取平均。它回答的是：“今天因子值高的股票，未来是否涨得更多？”

单标的上没有“横截面”，只有一条时间轴，所以要换成“时序 IC”：
    把每一天当成一个样本，看 因子_t 与 未来收益_t 的相关系数。
    它回答的是：“因子值高的那些日子，之后是不是真的涨？”

注意：因子与未来收益按 t 对齐，target[t] = close[t+h]/close[t]-1（h=预测周期）。
"""
from __future__ import annotations
from typing import Optional, Tuple

import torch
from torch import Tensor

from alphagen.data.calculator import TensorAlphaCalculator
from alphagen.data.expression import Expression
from alphagen.utils.correlation import _rank_data_1d, batch_pearsonr, batch_spearmanr
from alphagen.utils.pytorch_utils import normalize_by_day


def _clean_pair(a: Tensor, b: Tensor) -> Tuple[Tensor, Tensor]:
    """把 [T,1] 或 [T] 拉平，去掉 NaN/Inf 配对。"""
    a = a.reshape(-1).to(torch.float64)
    b = b.reshape(-1).to(torch.float64)
    m = torch.isfinite(a) & torch.isfinite(b)
    return a[m], b[m]


def ts_pearsonr(a: Tensor, b: Tensor, min_samples: int = 20) -> float:
    """时序 Pearson IC：corr(factor_t, target_t)。"""
    a, b = _clean_pair(a, b)
    if a.numel() < min_samples:
        return 0.0
    ac, bc = a - a.mean(), b - b.mean()
    denom = (ac.pow(2).sum() * bc.pow(2).sum()).sqrt()
    if denom < 1e-12:
        return 0.0
    return (ac * bc).sum().item() / denom.item()


def ts_spearmanr(a: Tensor, b: Tensor, min_samples: int = 20) -> float:
    """时序 Rank IC：对每天的因子值和目标值分别按时间排名再求相关。"""
    a, b = _clean_pair(a, b)
    if a.numel() < min_samples:
        return 0.0
    ra = _rank_data_1d(a)
    rb = _rank_data_1d(b)
    return ts_pearsonr(ra, rb, min_samples=min_samples)


def newey_west_tstat(ic_series: Tensor, lags: int = 5) -> float:
    """对一段逐期 IC 序列做 Newey-West 调整后的 t 统计量。

    用途：单标的“重叠收益”（如 20 日收益每天滚动）会让相邻 IC 高度自相关，
    直接算 mean/std 会显著高估 IC 的有效性。这里用 HAC 标准误修正。
    ic_series: [n_periods]
    """
    x = ic_series.reshape(-1).to(torch.float64)
    x = x[torch.isfinite(x)]
    n = x.numel()
    if n < 3:
        return 0.0
    mean = x.mean()
    e = x - mean
    gamma0 = (e * e).sum() / n
    var = gamma0.clone()
    for l in range(1, min(lags, n - 1) + 1):
        gamma_l = (e[l:] * e[:-l]).sum() / n
        w = 1.0 - l / (lags + 1.0)  # Bartlett 核
        var += 2.0 * w * gamma_l
    se = var.sqrt().item()          # sqrt(长期方差 long-run variance)
    # se!=se 检测 NaN：有限样本下 Bartlett 加权方差可能为负，sqrt 得 NaN，
    # 而 NaN<1e-12 为 False 会泄漏 NaN 污染 ICIR，这里一并拦截。
    if se < 1e-12 or se != se:
        return 0.0
    # Var(mean) = long_run_var / n  =>  t = mean / sqrt(long_run_var/n) = mean*sqrt(n)/se
    return (mean.item() / se) * (n ** 0.5)


class TimeSeriesAlphaCalculator(TensorAlphaCalculator):
    """单标的时间序列因子计算器。

    用法与 QLibStockDataCalculator 完全一样，只是把“按天横截面”换成“全时序”：
        calc = TimeSeriesAlphaCalculator(data, target=Expr)
        calc.calc_single_IC_ret(expr)      # 时序 IC
        calc.calc_single_rIC_ret(expr)     # 时序 Rank IC
        calc.calc_mutual_IC(e1, e2)        # 两因子时序相关性（去重用）
        calc.calc_pool_IC_ret(exprs, w)    # 组合因子时序 IC

    Parameters
    ----------
    data : SingleAssetData（或任何满足同名接口的容器）
    target : Expression
        预测目标，常用 Ref(close, -h)/close - 1（未来 h 日收益，h 为负 delta）。
    """

    def __init__(
        self,
        data,
        target: Optional[Expression] = None,
        rank_ic: bool = False,
        min_samples: int = 20,
        use_cache: bool = True,
        cache_size: int = 4096,
    ):
        self.data = data
        self.min_samples = min_samples
        self.rank_ic = rank_ic
        if target is not None:
            raw = target.evaluate(data)                # [n_days, 1]
            self._target = raw
        else:
            self._target = None
        super().__init__(self._target, use_cache=use_cache, cache_size=cache_size)

    @property
    def n_days(self) -> int:
        return self.data.n_days

    @property
    def target(self) -> Tensor:
        if self._target is None:
            raise ValueError("必须先设置 target 才能计算非 mutual 的 IC。")
        return self._target

    def _evaluate_alpha_impl(self, expr: Expression) -> Tensor:
        """因子求值。单标的下不再按天横截面标准化（那会把因子归零）。

        这里可选地做“按时间”的标准化：去均值、除以时序标准差。
        IC 是相关系数，对线性缩放不敏感，所以标准化与否不影响单因子 IC；
        但组合多因子时统一量纲有帮助，故默认做全时序 z-score（仅在求值/评价阶段）。
        """
        v = expr.evaluate(self.data)                   # [n_days, 1]
        v = v.to(torch.float64)
        mask = torch.isfinite(v)
        if mask.any():
            mean = v[mask].mean()
            std = v[mask].std()
            if torch.isfinite(std) and std > 1e-12:
                v = (v - mean) / std
        v[~mask] = float("nan")
        return v

    def _calc_IC(self, value1: Tensor, value2: Tensor) -> float:
        if self.rank_ic:
            return ts_spearmanr(value1, value2, self.min_samples)
        return ts_pearsonr(value1, value2, self.min_samples)

    def _calc_rIC(self, value1: Tensor, value2: Tensor) -> float:
        return ts_spearmanr(value1, value2, self.min_samples)

    # ---- 保留给需要逐期 IC 的场景（例如 MeanStdAlphaPool / ICIR）----
    def calc_ic_series(self, expr: Expression, period: int = 20) -> Tensor:
        """把时间切成若干段，每段算一次时序 IC，返回 IC 序列。

        period 建议 >= 预测周期 h，并用不重叠切分以减弱重叠收益带来的自相关。
        """
        fac = self.evaluate_alpha(expr).reshape(-1)
        tgt = self.target.reshape(-1)
        n = fac.numel()
        ics = []
        for s in range(0, n, period):
            e = min(s + period, n)
            ic = self._calc_IC(fac[s:e], tgt[s:e])
            ics.append(ic)
        return torch.tensor(ics, dtype=torch.float64)

    def calc_icir(self, expr: Expression, period: int = 20) -> float:
        ic = self.calc_ic_series(expr, period)
        if ic.numel() < 2:
            return 0.0
        std = ic.std().item()
        return ic.mean().item() / std if std > 1e-12 else 0.0


def _cs_zscore_keep_nan(v: Tensor) -> Tensor:
    """逐日横截面 z-score：[T,N] -> [T,N]，保留 NaN 供下游掩码。

    Qlib 原版 normalize_by_day 会把 NaN 填 0，导致缺失标的被当成有效样本参与相关；
    这里保留 NaN，让 batch_pearsonr 的掩码与 min_stocks 能正确生效。
    IC 对逐日仿射变换不敏感，标准化只为多因子组合时统一量纲。
    """
    v = v.to(torch.float64)
    mask = torch.isfinite(v)
    n = mask.sum(dim=1).clamp(min=1)
    vv = torch.where(mask, v, torch.zeros_like(v))
    mean = vv.sum(dim=1) / n
    dev = torch.where(mask, v - mean[:, None], torch.zeros_like(v))
    std = (dev.pow(2).sum(dim=1) / n).sqrt()
    out = dev / std[:, None].clamp(min=1e-12)
    out = torch.where(mask, out, torch.full_like(out, float("nan")))
    return out


class CrossSectionAlphaCalculator(TensorAlphaCalculator):
    """横截面 IC 计算器（Qlib 口径，N>1 为原生形态）。

    逐日：对所有标的的因子值与目标值求横截面相关；再对时间取平均。
    与原版 QLibStockDataCalculator 一致，但：
      1) 用 _cs_zscore_keep_nan 保留缺失标的的 NaN（原版填 0）；
      2) 支持 min_stocks：跳过每日有效标的不足的日子。

    与 TimeSeriesAlphaCalculator 接口完全对齐，因此 MseAlphaPool / MeanStdAlphaPool /
    AlphaEnv（RL）/ 5 种挖掘方法都无需改动即可复用。

    Parameters
    ----------
    data : PanelData（或任何 n_stocks>1、满足 StockData 接口的容器）
    target : Expression，常用 Ref(close,-h)/close-1；在 [T,N] 上求值
    rank_ic : bool，用 Spearman 取代 Pearson
    min_stocks : int，每日参与横截面 IC 的最少有效标的数
    """

    def __init__(
        self,
        data,
        target: Optional[Expression] = None,
        rank_ic: bool = False,
        min_stocks: int = 5,
        use_cache: bool = True,
        cache_size: int = 4096,
    ):
        self.data = data
        self.rank_ic = rank_ic
        self.min_stocks = max(2, int(min_stocks))
        if target is not None:
            raw = target.evaluate(data)                # [T, N]
            self._target = _cs_zscore_keep_nan(raw)
        else:
            self._target = None
        super().__init__(self._target, use_cache=use_cache, cache_size=cache_size)

    @property
    def n_days(self) -> int:
        return self.data.n_days

    def _evaluate_alpha_impl(self, expr: Expression) -> Tensor:
        return _cs_zscore_keep_nan(expr.evaluate(self.data))   # [T, N]

    def _daily_ic(self, value1: Tensor, value2: Tensor, spearman: bool = False) -> float:
        corr = batch_spearmanr(value1, value2) if spearman else batch_pearsonr(value1, value2)
        n_valid = (torch.isfinite(value1) & torch.isfinite(value2)).sum(dim=1)
        ok = torch.isfinite(corr) & (n_valid >= self.min_stocks)
        if int(ok.sum()) < 5:
            return 0.0
        return float(corr[ok].mean().item())

    def _calc_IC(self, value1: Tensor, value2: Tensor) -> float:
        return self._daily_ic(value1, value2, spearman=self.rank_ic)

    def _calc_rIC(self, value1: Tensor, value2: Tensor) -> float:
        return self._daily_ic(value1, value2, spearman=True)

    def calc_ic_series(self, expr: Expression, period: int = 20) -> Tensor:
        """逐日横截面 IC 序列（保留每日一个值，供 ICIR 用）。"""
        fac = self.evaluate_alpha(expr)
        corr = batch_spearmanr(fac, self.target) if self.rank_ic else batch_pearsonr(fac, self.target)
        n_valid = (torch.isfinite(fac) & torch.isfinite(self.target)).sum(dim=1)
        corr = torch.where(
            torch.isfinite(corr) & (n_valid >= self.min_stocks),
            corr,
            torch.zeros_like(corr),
        )
        return corr.reshape(-1).to(torch.float64)

    def calc_icir(self, expr: Expression, period: int = 20) -> float:
        ic = self.calc_ic_series(expr, period)
        if ic.numel() < 2:
            return 0.0
        std = ic.std().item()
        return ic.mean().item() / std if std > 1e-12 else 0.0
