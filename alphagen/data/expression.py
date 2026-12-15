from abc import ABCMeta, abstractmethod
from typing import List, Type, Union, Tuple, Optional

import torch
from torch import Tensor
from alphagen.data.feature_type import StockData, FeatureType


_ExprOrFloat = Union["Expression", float]
_DTimeOrInt = Union["DeltaTime", int]


class OutOfDataRangeError(IndexError):
    pass


class Expression(metaclass=ABCMeta):
    @abstractmethod
    def evaluate(self, data: StockData, period: slice = slice(0, 1)) -> Tensor: ...

    def __repr__(self) -> str: return str(self)

    def __add__(self, other: _ExprOrFloat) -> "Add": return Add(self, other)
    def __radd__(self, other: float) -> "Add": return Add(other, self)
    def __sub__(self, other: _ExprOrFloat) -> "Sub": return Sub(self, other)
    def __rsub__(self, other: float) -> "Sub": return Sub(other, self)
    def __mul__(self, other: _ExprOrFloat) -> "Mul": return Mul(self, other)
    def __rmul__(self, other: float) -> "Mul": return Mul(other, self)
    def __truediv__(self, other: _ExprOrFloat) -> "Div": return Div(self, other)
    def __rtruediv__(self, other: float) -> "Div": return Div(other, self)
    def __pow__(self, other: _ExprOrFloat) -> "Pow": return Pow(self, other)
    def __rpow__(self, other: float) -> "Pow": return Pow(other, self)
    def __pos__(self) -> "Expression": return self
    def __neg__(self) -> "Sub": return Sub(0., self)
    def __abs__(self) -> "Abs": return Abs(self)

    @property
    @abstractmethod
    def is_featured(self) -> bool: ...


class Feature(Expression):
    def __init__(self, feature: FeatureType) -> None:
        self._feature = feature

    def evaluate(self, data: StockData, period: slice = slice(0, 1)) -> Tensor:
        assert period.step == 1 or period.step is None
        if (period.start < -data.max_backtrack_days or
                period.stop - 1 > data.max_future_days):
            raise OutOfDataRangeError()
        start = period.start + data.max_backtrack_days
        stop = period.stop + data.max_backtrack_days + data.n_days - 1
        return data.data[start:stop, int(self._feature), :]

    def __str__(self) -> str: return '$' + self._feature.name.lower()

    @property
    def is_featured(self): return True


class Constant(Expression):
    def __init__(self, value: float) -> None:
        self.value = value

    def evaluate(self, data: StockData, period: slice = slice(0, 1)) -> Tensor:
        assert period.step == 1 or period.step is None
        if (period.start < -data.max_backtrack_days or
                period.stop - 1 > data.max_future_days):
            raise OutOfDataRangeError()
        device = data.data.device
        dtype = data.data.dtype
        days = period.stop - period.start - 1 + data.n_days
        return torch.full(size=(days, data.n_stocks),
                          fill_value=self.value, dtype=dtype, device=device)

    def __str__(self) -> str: return str(self.value)

    @property
    def is_featured(self): return False


class DeltaTime(Expression):
    # This is not something that should be in the final expression
    # It is only here for simplicity in the implementation of the tree builder
    def __init__(self, delta_time: int) -> None:
        self._delta_time = delta_time

    def evaluate(self, data: StockData, period: slice = slice(0, 1)) -> Tensor:
        assert False, "Should not call evaluate on delta time"

    def __str__(self) -> str: return f"{self._delta_time}d"

    @property
    def is_featured(self): return False


def _into_expr(value: _ExprOrFloat) -> "Expression":
    return value if isinstance(value, Expression) else Constant(value)


def _into_delta_time(value: Union[int, DeltaTime]) -> DeltaTime:
    return value if isinstance(value, DeltaTime) else DeltaTime(value)


# Operator base classes

class Operator(Expression):
    @classmethod
    @abstractmethod
    def n_args(cls) -> int: ...

    @classmethod
    @abstractmethod
    def category_type(cls) -> Type["Operator"]: ...

    @classmethod
    @abstractmethod
    def validate_parameters(cls, *args) -> Optional[str]: ...

    @classmethod
    def _check_arity(cls, *args) -> Optional[str]:
        arity = cls.n_args()
        if len(args) == arity:
            return None
        else:
            return f"{cls.__name__} expects {arity} operand(s), but received {len(args)}"

    @classmethod
    def _check_exprs_featured(cls, args: list) -> Optional[str]:
        any_is_featured: bool = False
        for i, arg in enumerate(args):
            if not isinstance(arg, (Expression, float)):
                return f"{arg} is not a valid expression"
            if isinstance(arg, DeltaTime):
                return f"{cls.__name__} expects a normal expression for operand {i + 1}, " \
                       f"but got {arg} (a DeltaTime)"
            any_is_featured = any_is_featured or (isinstance(arg, Expression) and arg.is_featured)
        if not any_is_featured:
            if len(args) == 1:
                return f"{cls.__name__} expects a featured expression for its operand, " \
                       f"but {args[0]} is not featured"
            else:
                return f"{cls.__name__} expects at least one featured expression for its operands, " \
                       f"but none of {args} is featured"
        return None

    @classmethod
    def _check_delta_time(cls, arg) -> Optional[str]:
        if not isinstance(arg, (DeltaTime, int)):
            return f"{cls.__name__} expects a DeltaTime as its last operand, but {arg} is not"
        return None

    @property
    @abstractmethod
    def operands(self) -> Tuple[Expression, ...]: ...

    def __str__(self) -> str:
        return f"{type(self).__name__}({','.join(str(op) for op in self.operands)})"


class UnaryOperator(Operator):
    def __init__(self, operand: _ExprOrFloat) -> None:
        self._operand = _into_expr(operand)

    @classmethod
    def n_args(cls) -> int: return 1

    @classmethod
    def category_type(cls): return UnaryOperator

    @classmethod
    def validate_parameters(cls, *args) -> Optional[str]:
        return cls._check_arity(*args) or cls._check_exprs_featured([args[0]])

    def evaluate(self, data: StockData, period: slice = slice(0, 1)) -> Tensor:
        return self._apply(self._operand.evaluate(data, period))

    @abstractmethod
    def _apply(self, operand: Tensor) -> Tensor: ...

    @property
    def operands(self): return self._operand,

    @property
    def is_featured(self): return self._operand.is_featured


class BinaryOperator(Operator):
    def __init__(self, lhs: _ExprOrFloat, rhs: _ExprOrFloat) -> None:
        self._lhs = _into_expr(lhs)
        self._rhs = _into_expr(rhs)

    @classmethod
    def n_args(cls) -> int: return 2

    @classmethod
    def category_type(cls): return BinaryOperator

    @classmethod
    def validate_parameters(cls, *args) -> Optional[str]:
        return cls._check_arity(*args) or cls._check_exprs_featured([args[0], args[1]])

    def evaluate(self, data: StockData, period: slice = slice(0, 1)) -> Tensor:
        return self._apply(self._lhs.evaluate(data, period), self._rhs.evaluate(data, period))

    @abstractmethod
    def _apply(self, lhs: Tensor, rhs: Tensor) -> Tensor: ...

    def __str__(self) -> str: return f"{type(self).__name__}({self._lhs},{self._rhs})"

    @property
    def operands(self): return self._lhs, self._rhs

    @property
    def is_featured(self): return self._lhs.is_featured or self._rhs.is_featured


class RollingOperator(Operator):
    def __init__(self, operand: _ExprOrFloat, delta_time: _DTimeOrInt) -> None:
        self._operand = _into_expr(operand)
        self._delta_time = _into_delta_time(delta_time)._delta_time

    @classmethod
    def n_args(cls) -> int: return 2

    @classmethod
    def category_type(cls): return RollingOperator

    @classmethod
    def validate_parameters(cls, *args) -> Optional[str]:
        return (cls._check_arity(*args)
                or cls._check_exprs_featured([args[0]])
                or cls._check_delta_time(args[1]))

    def evaluate(self, data: StockData, period: slice = slice(0, 1)) -> Tensor:
        start = period.start - self._delta_time + 1
        stop = period.stop
        # L: period length (requested time window length)
        # W: window length (dt for rolling)
        # S: stock count
        values = self._operand.evaluate(data, slice(start, stop))   # (L+W-1, S)
        values = values.unfold(0, self._delta_time, 1)              # (L, S, W)
        return self._apply(values)                                  # (L, S)

    @abstractmethod
    def _apply(self, operand: Tensor) -> Tensor: ...

    @property
    def operands(self): return self._operand, DeltaTime(self._delta_time)

    @property
    def is_featured(self): return self._operand.is_featured


class PairRollingOperator(Operator):
    def __init__(self, lhs: _ExprOrFloat, rhs: _ExprOrFloat, delta_time: _DTimeOrInt) -> None:
        self._lhs = _into_expr(lhs)
        self._rhs = _into_expr(rhs)
        self._delta_time = _into_delta_time(delta_time)._delta_time

    @classmethod
    def n_args(cls) -> int: return 3

    @classmethod
    def category_type(cls): return PairRollingOperator

    @classmethod
    def validate_parameters(cls, *args) -> Optional[str]:
        return (cls._check_arity(*args)
                or cls._check_exprs_featured([args[0], args[1]])
                or cls._check_delta_time(args[2]))

    def _unfold_one(self, expr: Expression,
                    data: StockData, period: slice = slice(0, 1)) -> Tensor:
        start = period.start - self._delta_time + 1
        stop = period.stop
        # L: period length (requested time window length)
        # W: window length (dt for rolling)
        # S: stock count
        values = expr.evaluate(data, slice(start, stop))            # (L+W-1, S)
        return values.unfold(0, self._delta_time, 1)                # (L, S, W)

    def evaluate(self, data: StockData, period: slice = slice(0, 1)) -> Tensor:
        lhs = self._unfold_one(self._lhs, data, period)
        rhs = self._unfold_one(self._rhs, data, period)
        return self._apply(lhs, rhs)                                # (L, S)

    @abstractmethod
    def _apply(self, lhs: Tensor, rhs: Tensor) -> Tensor: ...

    @property
    def operands(self): return self._lhs, self._rhs, DeltaTime(self._delta_time)

    @property
    def is_featured(self): return self._lhs.is_featured or self._rhs.is_featured


# Operator implementations

class Abs(UnaryOperator):
    def _apply(self, operand: Tensor) -> Tensor: return operand.abs()


class Sign(UnaryOperator):
    def _apply(self, operand: Tensor) -> Tensor: return operand.sign()


class Log(UnaryOperator):
    def _apply(self, operand: Tensor) -> Tensor: return operand.log()


class Sqrt(UnaryOperator):
    """平方根：对绝对值开方，避免负数/负因子值产生 NaN。"""
    def _apply(self, operand: Tensor) -> Tensor: return operand.abs().sqrt()


class Inverse(UnaryOperator):
    """倒数 1/x：|x|<1e-6 时置 0，避免除零导致 inf 污染 IC。"""
    def _apply(self, operand: Tensor) -> Tensor:
        almost_zero = operand.abs() < 1e-6
        safe = torch.where(almost_zero, torch.ones_like(operand), operand)
        return torch.where(almost_zero, torch.zeros_like(operand), 1.0 / safe)


class Sin(UnaryOperator):
    """正弦：捕捉周期性（如星期/月份效应），输入为弧度。"""
    def _apply(self, operand: Tensor) -> Tensor: return operand.sin()


class Cos(UnaryOperator):
    """余弦：与 Sin 配套捕捉周期性，输入为弧度。"""
    def _apply(self, operand: Tensor) -> Tensor: return operand.cos()


class CSRank(UnaryOperator):
    def _apply(self, operand: Tensor) -> Tensor:
        nan_mask = operand.isnan()
        n = (~nan_mask).sum(dim=1, keepdim=True)
        rank = operand.argsort().argsort() / n
        rank[nan_mask] = torch.nan
        return rank


class Add(BinaryOperator):
    def _apply(self, lhs: Tensor, rhs: Tensor) -> Tensor: return lhs + rhs


class Sub(BinaryOperator):
    def _apply(self, lhs: Tensor, rhs: Tensor) -> Tensor: return lhs - rhs


class Mul(BinaryOperator):
    def _apply(self, lhs: Tensor, rhs: Tensor) -> Tensor: return lhs * rhs


class Div(BinaryOperator):
    def _apply(self, lhs: Tensor, rhs: Tensor) -> Tensor: return lhs / rhs


class Pow(BinaryOperator):
    def _apply(self, lhs: Tensor, rhs: Tensor) -> Tensor: return lhs ** rhs


class Mod(BinaryOperator):
    """取模 lhs % rhs：rhs 接近 0 时置 0，避免 NaN/inf。"""
    def _apply(self, lhs: Tensor, rhs: Tensor) -> Tensor:
        almost_zero = rhs.abs() < 1e-6
        safe = torch.where(almost_zero, torch.ones_like(rhs), rhs)
        return torch.where(almost_zero, torch.zeros_like(lhs), torch.fmod(lhs, safe))


class Greater(BinaryOperator):
    def _apply(self, lhs: Tensor, rhs: Tensor) -> Tensor: return lhs.max(rhs)


class Less(BinaryOperator):
    def _apply(self, lhs: Tensor, rhs: Tensor) -> Tensor: return lhs.min(rhs)


class Ref(RollingOperator):
    # Ref is not *really* a rolling operator, in that other rolling operators
    # deal with the values in (-dt, 0], while Ref only deal with the values
    # at -dt. Nonetheless, it should be classified as rolling since it modifies
    # the time window.

    def evaluate(self, data: StockData, period: slice = slice(0, 1)) -> Tensor:
        start = period.start - self._delta_time
        stop = period.stop - self._delta_time
        return self._operand.evaluate(data, slice(start, stop))

    def _apply(self, operand: Tensor) -> Tensor:
        # This is just for fulfilling the RollingOperator interface
        ...


class Mean(RollingOperator):
    def _apply(self, operand: Tensor) -> Tensor: return operand.mean(dim=-1)


class Sum(RollingOperator):
    def _apply(self, operand: Tensor) -> Tensor: return operand.sum(dim=-1)


class Std(RollingOperator):
    def _apply(self, operand: Tensor) -> Tensor: return operand.std(dim=-1)


class Var(RollingOperator):
    def _apply(self, operand: Tensor) -> Tensor: return operand.var(dim=-1)


class Skew(RollingOperator):
    def _apply(self, operand: Tensor) -> Tensor:
        # skew = m3 / m2^(3/2)
        central = operand - operand.mean(dim=-1, keepdim=True)
        m3 = (central ** 3).mean(dim=-1)
        m2 = (central ** 2).mean(dim=-1)
        return m3 / m2 ** 1.5


class Kurt(RollingOperator):
    def _apply(self, operand: Tensor) -> Tensor:
        # kurt = m4 / var^2 - 3
        central = operand - operand.mean(dim=-1, keepdim=True)
        m4 = (central ** 4).mean(dim=-1)
        var = operand.var(dim=-1)
        return m4 / var ** 2 - 3


class Max(RollingOperator):
    def _apply(self, operand: Tensor) -> Tensor: return operand.max(dim=-1)[0]


class Min(RollingOperator):
    def _apply(self, operand: Tensor) -> Tensor: return operand.min(dim=-1)[0]


class Med(RollingOperator):
    def _apply(self, operand: Tensor) -> Tensor: return operand.median(dim=-1)[0]


class Mad(RollingOperator):
    def _apply(self, operand: Tensor) -> Tensor:
        central = operand - operand.mean(dim=-1, keepdim=True)
        return central.abs().mean(dim=-1)


class Rank(RollingOperator):
    def _apply(self, operand: Tensor) -> Tensor:
        n = operand.shape[-1]
        last = operand[:, :, -1, None]
        left = (last < operand).count_nonzero(dim=-1)
        right = (last <= operand).count_nonzero(dim=-1)
        result = (right + left + (right > left)) / (2 * n)
        return result


class ArgMax(RollingOperator):
    """窗口内最大值相对位置 (0..W-1)：用于「距最高点天数」类信号。"""
    def _apply(self, operand: Tensor) -> Tensor:
        return operand.argmax(dim=-1).to(operand.dtype)


class ArgMin(RollingOperator):
    """窗口内最小值相对位置 (0..W-1)：用于「距最低点天数」类信号。"""
    def _apply(self, operand: Tensor) -> Tensor:
        return operand.argmin(dim=-1).to(operand.dtype)


class Delta(RollingOperator):
    # Delta is not *really* a rolling operator, in that other rolling operators
    # deal with the values in (-dt, 0], while Delta only deal with the values
    # at -dt and 0. Nonetheless, it should be classified as rolling since it
    # modifies the time window.

    def evaluate(self, data: StockData, period: slice = slice(0, 1)) -> Tensor:
        start = period.start - self._delta_time
        stop = period.stop
        values = self._operand.evaluate(data, slice(start, stop))
        return values[self._delta_time:] - values[:-self._delta_time]

    def _apply(self, operand: Tensor) -> Tensor:
        # This is just for fulfilling the RollingOperator interface
        ...


class WMA(RollingOperator):
    def _apply(self, operand: Tensor) -> Tensor:
        n = operand.shape[-1]
        weights = torch.arange(n, dtype=operand.dtype, device=operand.device)
        weights /= weights.sum()
        return (weights * operand).sum(dim=-1)


class EMA(RollingOperator):
    def _apply(self, operand: Tensor) -> Tensor:
        n = operand.shape[-1]
        alpha = 1 - 2 / (1 + n)
        power = torch.arange(n, 0, -1, dtype=operand.dtype, device=operand.device)
        weights = alpha ** power
        weights /= weights.sum()
        return (weights * operand).sum(dim=-1)


class Cov(PairRollingOperator):
    def _apply(self, lhs: Tensor, rhs: Tensor) -> Tensor:
        n = lhs.shape[-1]
        clhs = lhs - lhs.mean(dim=-1, keepdim=True)
        crhs = rhs - rhs.mean(dim=-1, keepdim=True)
        return (clhs * crhs).sum(dim=-1) / (n - 1)


class Corr(PairRollingOperator):
    def _apply(self, lhs: Tensor, rhs: Tensor) -> Tensor:
        clhs = lhs - lhs.mean(dim=-1, keepdim=True)
        crhs = rhs - rhs.mean(dim=-1, keepdim=True)
        ncov = (clhs * crhs).sum(dim=-1)
        nlvar = (clhs ** 2).sum(dim=-1)
        nrvar = (crhs ** 2).sum(dim=-1)
        stdmul = (nlvar * nrvar).sqrt()
        stdmul[(nlvar < 1e-6) | (nrvar < 1e-6)] = 1
        return ncov / stdmul


class Beta(PairRollingOperator):
    """CAPM Beta = Cov(lhs,rhs) / Var(rhs)；Var 过小时置 0。"""
    def _apply(self, lhs: Tensor, rhs: Tensor) -> Tensor:
        clhs = lhs - lhs.mean(dim=-1, keepdim=True)
        crhs = rhs - rhs.mean(dim=-1, keepdim=True)
        ncov = (clhs * crhs).sum(dim=-1)
        nvar = (crhs ** 2).sum(dim=-1)
        almost_zero = nvar < 1e-6
        safe = torch.where(almost_zero, torch.ones_like(nvar), nvar)
        return torch.where(almost_zero, torch.zeros_like(ncov), ncov / safe)


# ---------------------------------------------------------------------------
# Alpha158 所需、现有 36 算子无法精确表达的原子算子。
# 全部沿用 RollingOperator(expr, window)，不新增三元/四元类别。
# 数值语义与 single_asset/alpha158.py 中已向量化的 pandas/numpy 实现逐项对齐，
# 并由 tests/test_alpha158_expressions.py 做契约守护。
# ---------------------------------------------------------------------------
_ALPHA158_EPS = 1e-12  # 与 Qlib Alpha158 的 QIBL_EPS 一致（数值保护，非用户参数）


def _centered_time(window: int, dtype, device) -> Tensor:
    """滚动窗口的隐式时间轴 t=0..window-1，中心化后用于回归类算子。"""
    t = torch.arange(window, dtype=dtype, device=device)
    return t - t.mean()


class Slope(RollingOperator):
    """Alpha158 BETA：过去 N 日价格对时间轴回归的斜率（不是 CAPM Beta）。"""
    def _apply(self, operand: Tensor) -> Tensor:
        d = operand.shape[-1]
        tc = _centered_time(d, operand.dtype, operand.device)
        denom = (tc ** 2).sum()
        ok = torch.isfinite(operand).all(dim=-1)
        centered = operand - operand.mean(dim=-1, keepdim=True)
        slope = (tc * centered).sum(dim=-1) / denom
        return torch.where(ok, slope, torch.full_like(slope, float("nan")))


class Rsquare(RollingOperator):
    """Alpha158 RSQR：过去 N 日价格对时间轴线性回归的 R²。"""
    def _apply(self, operand: Tensor) -> Tensor:
        d = operand.shape[-1]
        tc = _centered_time(d, operand.dtype, operand.device)
        sst_t = (tc ** 2).sum()
        ok = torch.isfinite(operand).all(dim=-1)
        wc = operand - operand.mean(dim=-1, keepdim=True)
        sst = (wc ** 2).sum(dim=-1)
        cov = (tc * wc).sum(dim=-1)
        r2 = (cov * cov) / (sst * sst_t)
        ok = ok & (sst >= _ALPHA158_EPS) & (sst_t >= _ALPHA158_EPS)
        return torch.where(ok, r2, torch.full_like(r2, float("nan")))


class Resi(RollingOperator):
    """Alpha158 RESI：最后一日实际值减时间回归拟合值。"""
    def _apply(self, operand: Tensor) -> Tensor:
        d = operand.shape[-1]
        t = torch.arange(d, dtype=operand.dtype, device=operand.device)
        tc = t - t.mean()
        denom = (tc ** 2).sum()
        ok = torch.isfinite(operand).all(dim=-1)
        centered = operand - operand.mean(dim=-1, keepdim=True)
        slope = (tc * centered).sum(dim=-1) / denom
        intercept = operand.mean(dim=-1) - slope * t.mean()
        resi = operand[..., -1] - (intercept + slope * t[-1])
        return torch.where(ok, resi, torch.full_like(resi, float("nan")))


class Quantile20(RollingOperator):
    """Alpha158 QTLD：窗口内 20% 分位数（线性插值），分位等级由算子名固定。"""
    _q = 0.2

    def _apply(self, operand: Tensor) -> Tensor:
        q = torch.quantile(operand, self._q, dim=-1, interpolation="linear")
        ok = torch.isfinite(operand).all(dim=-1)
        return torch.where(ok, q, torch.full_like(q, float("nan")))


class Quantile80(RollingOperator):
    """Alpha158 QTLU：窗口内 80% 分位数（线性插值），分位等级由算子名固定。"""
    _q = 0.8

    def _apply(self, operand: Tensor) -> Tensor:
        q = torch.quantile(operand, self._q, dim=-1, interpolation="linear")
        ok = torch.isfinite(operand).all(dim=-1)
        return torch.where(ok, q, torch.full_like(q, float("nan")))


class TSRank(RollingOperator):
    """Alpha158 RANK：当前值在窗口内的分位排名（越大越高）。

    注意：旧的 ``Rank`` 方向与 Qlib 相反（最小值接近 1），不能用于 Alpha158；
    本算子按 Qlib 语义实现为 ``(window <= last).sum() / N``。
    """
    def _apply(self, operand: Tensor) -> Tensor:
        d = operand.shape[-1]
        last = operand[..., -1:]
        ranked = (operand <= last).sum(dim=-1).to(operand.dtype) / d
        ok = torch.isfinite(last.squeeze(-1))
        return torch.where(ok, ranked, torch.full_like(ranked, float("nan")))


class IdxMax(RollingOperator):
    """Qlib IdxMax：距窗口最高点的天数（0..N-1）；Aroon 由 ``IdxMax/N`` 得到。"""
    def _apply(self, operand: Tensor) -> Tensor:
        d = operand.shape[-1]
        idx = (d - 1 - operand.argmax(dim=-1)).to(operand.dtype)
        ok = torch.isfinite(operand).all(dim=-1)
        return torch.where(ok, idx, torch.full_like(idx, float("nan")))


class IdxMin(RollingOperator):
    """Qlib IdxMin：距窗口最低点的天数（0..N-1）；Aroon 由 ``IdxMin/N`` 得到。"""
    def _apply(self, operand: Tensor) -> Tensor:
        d = operand.shape[-1]
        idx = (d - 1 - operand.argmin(dim=-1)).to(operand.dtype)
        ok = torch.isfinite(operand).all(dim=-1)
        return torch.where(ok, idx, torch.full_like(idx, float("nan")))


Operators: List[Type[Operator]] = [
    # Unary
    Abs, Sign, Log, Sqrt, Inverse, Sin, Cos, CSRank,
    # Binary
    Add, Sub, Mul, Div, Pow, Mod, Greater, Less,
    # Rolling
    Ref, Mean, Sum, Std, Var, Skew, Kurt, Max, Min,
    Med, Mad, Rank, ArgMax, ArgMin, Delta, WMA, EMA,
    # Pair rolling
    Cov, Corr, Beta,
    # Alpha158 缺口：单输入滚动（隐式时间轴/分位/排名/极值位置）
    Slope, Rsquare, Resi, Quantile20, Quantile80, TSRank, IdxMax, IdxMin,
]
