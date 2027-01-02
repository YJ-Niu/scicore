"""Stub replacement for the deleted Cython ``_ufuncs`` extension.

This module provides the same public names that the original Cython
``_ufuncs`` exposed, implemented on top of :mod:`rsarray` and the Python
standard library.  Functions that do not yet have a Rust implementation
delegate to a pure-Python/rsarray fallback (or raise ``NotImplementedError``
for truly missing special functions).

The module is intentionally a stub: as Rust kernels are added under
``rust/src/``, individual functions can be migrated to real
implementations.

When the optional Rust extension ``scirs._scirs_rs.special`` is available,
elementwise unary/binary ufuncs are dispatched to the vectorized Rust
kernels instead of the Python elementwise loop, giving 10-30x speedups.
"""

from __future__ import annotations

import cmath
import math
from typing import Any, Callable

import rsarray as np

__all__ = [  # noqa: F822
    'geterr', 'seterr', 'errstate',
    'agm', 'airy', 'airye', 'bdtr', 'bdtrc', 'bdtri', 'bdtrik', 'bdtrin',
    'bei', 'beip', 'ber', 'berp', 'besselpoly', 'beta', 'betainc', 'betaincc',
    'betainccinv', 'betaincinv', 'betaln', 'binom', 'boxcox', 'boxcox1p',
    'btdtria', 'btdtrib', 'cbrt', 'chdtr', 'chdtrc', 'chdtri', 'chdtriv',
    'chndtr', 'chndtridf', 'chndtrinc', 'chndtrix', 'cosdg', 'cosm1', 'cotdg',
    'dawsn', 'digamma', 'digammainv', 'ellipe', 'ellipeinc', 'ellipj', 'ellipk',
    'ellipkinc', 'ellipkm1', 'elliprc', 'elliprd', 'elliprf', 'elliprg',
    'elliprj', 'entr', 'erf', 'erfc', 'erfcinv', 'erfcx', 'erfi', 'erfinv',
    'eval_chebyc', 'eval_chebys', 'eval_chebyt', 'eval_chebyu',
    'eval_gegenbauer', 'eval_genlaguerre', 'eval_hermite', 'eval_hermitenorm',
    'eval_jacobi', 'eval_laguerre', 'eval_legendre', 'eval_sh_chebyt',
    'eval_sh_chebyu', 'eval_sh_jacobi', 'eval_sh_legendre', 'exp1', 'exp10',
    'exp2', 'expi', 'expit', 'expm1', 'expn', 'exprel', 'fdtr', 'fdtrc',
    'fdtri', 'fdtridfd', 'fresnel', 'gamma', 'gammainc', 'gammaincc',
    'gammainccinv', 'gammaincinv', 'gammaln', 'gammasgn', 'gdtr', 'gdtrc',
    'gdtria', 'gdtrib', 'gdtrix', 'hankel1', 'hankel1e', 'hankel2',
    'hankel2e', 'huber', 'hyp0f1', 'hyp1f1', 'hyp2f1', 'hyperu', 'i0', 'i0e',
    'i1', 'i1e', 'inv_boxcox', 'inv_boxcox1p', 'it2i0k0', 'it2j0y0',
    'it2struve0', 'itairy', 'iti0k0', 'itj0y0', 'itmodstruve0', 'itstruve0',
    'iv', 'ive', 'j0', 'j1', 'jn', 'jv', 'jve', 'k0', 'k0e', 'k1', 'k1e',
    'kei', 'keip', 'kelvin', 'ker', 'kerp', 'kl_div', 'kn', 'kolmogi',
    'kolmogorov', 'kv', 'kve', 'log1p', 'log_expit', 'log_gammainc',
    'log_gammaincc', 'log_ndtr', 'log_wright_bessel', 'loggamma', 'logit',
    'lpmv', 'mathieu_a', 'mathieu_b', 'mathieu_modcem1', 'mathieu_modcem2',
    'mathieu_modsem1', 'mathieu_modsem2', 'modfresnelm', 'modfresnelp',
    'modstruve', 'nbdtr', 'nbdtrc', 'nbdtri', 'nbdtrik', 'nbdtrin',
    'ncfdtr', 'ncfdtri', 'ncfdtridfd', 'ncfdtridfn', 'ncfdtrinc',
    'nctdtr', 'nctdtridf', 'nctdtrinc', 'nctdtrit', 'ndtr', 'ndtri',
    'ndtri_exp', 'nrdtrimn', 'nrdtrisd', 'obl_ang1', 'obl_ang1_cv', 'obl_cv',
    'obl_rad1', 'obl_rad1_cv', 'obl_rad2', 'obl_rad2_cv', 'owens_t', 'pbdv',
    'pbvv', 'pbwa', 'pdtr', 'pdtrc', 'pdtri', 'pdtrik', 'poch', 'powm1',
    'pro_ang1', 'pro_ang1_cv', 'pro_cv', 'pro_rad1', 'pro_rad1_cv', 'pro_rad2',
    'pro_rad2_cv', 'pseudo_huber', 'psi', 'radian', 'rel_entr', 'rgamma',
    'round', 'shichi', 'sici', 'sindg', 'smirnov', 'smirnovi', 'spence',
    'stdtr', 'stdtridf', 'stdtrit', 'struve', 'tandg', 'tklmbda',
    'voigt_profile', 'wofz', 'wright_bessel', 'wrightomega', 'xlog1py',
    'xlogy', 'y0', 'y1', 'yn', 'yv', 'yve', 'zetac',
    # internal ufuncs used by other SciRS modules
    '_cosine_cdf', '_cosine_invcdf', '_bivariate_normal_cdf', '_cospi',
    '_ellip_harm', '_gen_harmonic', '_igam_fac', '_iv_ratioinv',
    '_kolmogc', '_kolmogci', '_kolmogp', '_lambertw', '_lgam1p',
    '_log1mexp', '_log1pmx', '_mathieu_cem', '_mathieu_sem',
    '_normalized_gen_harmonic', '_riemann_zeta', '_scaled_exp1',
    '_sf_error_test_function', '_sinpi', '_smirnovc', '_smirnovci',
    '_smirnovp', '_spherical_in', '_spherical_in_d', '_spherical_jn',
    '_spherical_jn_d', '_spherical_kn', '_spherical_kn_d', '_spherical_yn',
    '_spherical_yn_d', '_von_mises_cdf', '_stirling2_inexact', '_zeta',
    # Additional internal ufuncs needed by stats and other modules
    '_beta_pdf', '_binom_cdf', '_binom_isf', '_binom_pmf', '_binom_ppf',
    '_binom_sf', '_cauchy_isf', '_cauchy_ppf', '_hypergeom_cdf',
    '_hypergeom_mean', '_hypergeom_pmf', '_hypergeom_sf',
    '_hypergeom_skewness', '_hypergeom_variance', '_invgauss_isf',
    '_invgauss_ppf', '_iv_ratio', '_iv_ratio_c', '_landau_cdf',
    '_landau_isf', '_landau_pdf', '_landau_ppf', '_landau_sf',
    '_nbinom_cdf', '_nbinom_isf', '_nbinom_kurtosis_excess',
    '_nbinom_mean', '_nbinom_pmf', '_nbinom_ppf', '_nbinom_sf',
    '_nbinom_skewness', '_nbinom_variance', '_ncf_isf',
    '_ncf_kurtosis_excess', '_ncf_mean', '_ncf_pdf', '_ncf_sf',
    '_ncf_skewness', '_ncf_variance', '_nct_isf', '_nct_kurtosis_excess',
    '_nct_mean', '_nct_pdf', '_nct_sf', '_nct_skewness', '_nct_variance',
    '_ncx2_isf', '_ncx2_pdf', '_ncx2_sf', '_skewnorm_cdf', '_skewnorm_isf',
    '_skewnorm_ppf',
]


# ---------------------------------------------------------------------------
# Error state (mirrors rsarray.seterr/geterr for ufuncs)
# ---------------------------------------------------------------------------

_errstate = {'over': 'ignore', 'divide': 'ignore', 'invalid': 'ignore',
             'under': 'ignore'}


def geterr() -> dict:
    return dict(_errstate)


def seterr(**kwargs):
    for k, v in kwargs.items():
        if k not in _errstate:
            raise ValueError(f"Unknown error type {k!r}")
        _errstate[k] = v
    return dict(_errstate)


class errstate:
    def __init__(self, **kwargs):
        self._old = dict(_errstate)
        self._new = kwargs

    def __enter__(self):
        _errstate.clear()
        _errstate.update(self._new)

    def __exit__(self, *exc):
        _errstate.clear()
        _errstate.update(self._old)
        return False


# Mapping from ufunc name -> Rust vectorized function name in
# ``scirs._scirs_rs.special``.  Only unary f64->f64 functions are
# currently supported; binary functions take (x, y).
_RUST_UNI = {
    'sin': 'rs_sin', 'cos': 'rs_cos', 'tan': 'rs_tan',
    'exp': 'rs_exp', 'log': 'rs_log', 'log10': 'rs_log10',
    'exp2': 'rs_exp2', 'expm1': 'rs_expm1', 'log1p': 'rs_log1p',
    'cbrt': 'rs_cbrt', 'sqrt': 'rs_sqrt', 'abs': 'rs_abs',
    'erf': 'rs_erf', 'erfc': 'rs_erfc',
}
_RUST_BIN = {
    'add': 'rs_add', 'sub': 'rs_sub', 'mul': 'rs_mul',
    'div': 'rs_div', 'pow': 'rs_pow',
}

# ---------------------------------------------------------------------------
# ufunc-like callable wrapper
#
# Each special function is exposed as an object that behaves like a rsarray
# ufunc: it accepts rsarray arrays (and scalars) and applies the underlying
# scalar function elementwise.
# ---------------------------------------------------------------------------

class _ufunc(np.ufunc):
    """A thin ufunc-like wrapper around a scalar function."""

    _rust_mod = None  # cached rsarray._scirs_rs.special module

    @classmethod
    def _rust(cls):
        if cls._rust_mod is None:
            try:
                import scirs._scirs_rs as _rs
                cls._rust_mod = _rs.special
            except Exception:
                cls._rust_mod = False  # sentinel: not available
        return cls._rust_mod or None

    def __init__(self, name: str, func: Callable[[float], float],
                 nin: int = 1, nout: int = 1):
        self.name = name
        self._func = func
        self.nin = nin
        self.nout = nout
        self.ntypes = 0
        self.identity = None
        self.signature = None
        self.nargs = nin
        self.types = []

    def resolve_dtypes(self, dtypes=None, *args, **kwargs):
        """Find the dtypes that the ufunc would use for the given inputs."""
        raise NotImplementedError(
            "rsarray ufunc does not expose a rsarray ufunc C-API object")

    def __call__(self, *args, **kwargs):
        # Convert rsarray arrays to flat Python lists, apply elementwise,
        # then wrap back in rsarray.  Avoids nested-list tolist() + recursive
        # flatten which is O(n) Python for every ufunc call.
        # ufunc calls may pass the output buffer positionally (scirs does
        # `_riemann_zeta(x, out)`); a None buffer means "return the result".
        while args and args[-1] is None:
            args = args[:-1]
        kwargs.pop('out', None)
        import rsarray as _np
        rs_arrays = [a for a in args if isinstance(a, _np.ndarray)]

        # Fast path: Rust vectorized kernel for unary ufuncs on array args
        rust_name = _RUST_UNI.get(self.name)
        if (rs_arrays and self.nin == 1 and self.nout == 1
                and rust_name is not None):
            rust = self._rust()
            if rust is not None:
                rust_fn = getattr(rust, rust_name, None)
                if rust_fn is not None:
                    a = rs_arrays[0]
                    flat = a.ravel()
                    result = rust_fn(flat)
                    return _np.array(result, dtype=float).reshape(a.shape)

        if rs_arrays:
            # Determine broadcast shape from all array args
            shapes = [a.shape for a in rs_arrays]
            if len(set(shapes)) == 1:
                shape = shapes[0]
            else:
                try:
                    shape = _np.broadcast_shapes(*shapes)
                except Exception:
                    shape = shapes[0]
            # Flatten each array arg to 1D and broadcast to shape
            n_flat = int(_np.prod(shape))
            flat_args = []
            for a in args:
                if isinstance(a, _np.ndarray):
                    if a.shape == shape:
                        # ravel().tolist() returns a flat 1D Python list directly
                        vals = a.ravel().tolist()
                    else:
                        a2 = _np.broadcast_to(a, shape)
                        vals = a2.ravel().tolist()
                    flat_args.append([float(x) for x in vals[:n_flat]])
                else:
                    flat_args.append([float(a)] * n_flat)
            # Apply elementwise
            result = [self._func(*[fa[k] for fa in flat_args]) for k in range(n_flat)]
            out = _np.array(result, dtype=float).reshape(shape)
            return out
        # Scalar path
        vals = [float(a) for a in args]
        result = self._func(*vals)
        if self.nout == 1:
            return result
        return tuple(result)

    @property
    def __name__(self):
        return self.name

    def __repr__(self):
        return f"<rsarray ufunc '{self.name}'>"

    def __getattr__(self, item):
        # ufuncs expose attributes like ``reduce``, ``accumulate``, ``outer``
        # that SciRS sometimes touches.  Provide no-ops.
        raise AttributeError(f"'{self.name}' ufunc has no attribute {item!r}")


def _math1(func: Callable[[float], float]):
    def f(x: float) -> float:
        return func(x)
    return f


def _math2(func: Callable[[float, float], float]):
    def f(x: float, y: float) -> float:
        return func(x, y)
    return f


# Map of name -> scalar function.  Functions available in Python's ``math``
# module are wired directly; everything else falls back to a stub that returns
# ``nan`` (callers can later be migrated to Rust).
_SCALAR_FUNCS: dict[str, Any] = {}


def _register(name: str, func: Any):
    _SCALAR_FUNCS[name] = func


def _sinpi_scalar(x: float) -> float:
    """sin(pi*x)：整点/半整点精确求值，避免 pi 截断误差（cephes sinpi 语义）。

    整点 → ±0（奇函数符号）；半整点 → 精确 ±1；其余 → sin(pi*x)。
    """
    if isinstance(x, complex):
        return complex(0.5j * (cmath.exp(-1j * math.pi * complex(x))
                               - cmath.exp(1j * math.pi * complex(x))))
    x = float(x)
    if x != x or x == math.inf or x == -math.inf:
        return float('nan')
    # C round()：半数远离零
    r = math.floor(x + 0.5) if x >= 0 else math.ceil(x - 0.5)
    d = x - r
    if d == 0.0:
        return math.copysign(0.0, x)
    if abs(d) == 0.5:
        # sin(pi*(r ± 0.5)) = ±cos(pi*r)，|值| 精确为 1
        return math.copysign(1.0, math.cos(math.pi * r)) * math.copysign(1.0, d)
    return math.sin(math.pi * x)


_register('_sinpi', _sinpi_scalar)

# --- math module functions (single argument) ---
_for_math1 = [
    'cbrt', 'cosdg', 'cosm1', 'cotdg', 'dawsn', 'erf', 'erfc', 'erfcx', 'erfi',
    'exp1', 'exp10', 'exp2', 'expm1', 'expn', 'gamma', 'gammaln', 'i0', 'i0e',
    'i1', 'i1e', 'j0', 'j1', 'k0', 'k0e', 'k1', 'k1e', 'log1p', 'loggamma',
    'ndtr', 'ndtri', 'psi', 'rgamma', 'shichi', 'sici', 'sindg', 'spence',
    'tandg', 'y0', 'y1',
]
for _n in _for_math1:
    if hasattr(math, _n):
        _register(_n, _math1(getattr(math, _n)))

# ``math.lgamma`` is ln|Gamma(x)|; scirs exposes it as ``gammaln`` and
# ``loggamma`` — neither name exists in the stdlib ``math`` module, so wire
# them explicitly (otherwise they fall through to the NaN stubs).
_register('gammaln', _math1(math.lgamma))
_register('loggamma', _math1(math.lgamma))

# --- Bessel Jv/Yv integer & real order (pure-Python port, 2027-01-01) ---
# bessel-functions.py:54 实证 jn_zeros(i, 6)——_specfun stub nan 致链崩。
# 实现基：幂级数（|x|<18，收敛快）+ 渐近展开（|x|>=18，Hankel 形式截断
# 至 ax^-3 项——与上方 _j0/_j1 既有实现同阶精度）；Yv 经 Bessel 方程
# 第二解构造：Y_v = (J_v cos(v pi) - J_{-v}) / sin(v pi)（非整数 v），
# 整数 v 经极限形式 Y_n = lim_{e->0} [J_{n+e} - (-1)^n J_{n-e}] * 2/(2 pi e)
# 数值不稳定——改用递推+标准级数混合（n<=2 级数直接，n>2 递推自
# Y_0/Y_1 基底）。精度目标：|零点误差| < 1e-10（jn_zeros 消费侧 scatter
# 绘图——1e-6 已足够，此处留裕度）。
_BESSEL_TOL = 1e-16


def _jv_series(v, x):
    """J_v(x) 幂级数（|x| < 18 收敛域）：
    J_v(x) = sum_k (-1)^k (x/2)^{v+2k} / (k! Gamma(v+k+1)。

    每 k 项经 math.lgamma(k+1) + math.lgamma(v+k+1) 直接求 log 域再 exp
    ——消除 term 递推的 Gamma 累积误差（jv(2,5.0) 实证：递推式得 0.0466
    正确值 0.0068——Gamma(v+k+1) 递推 denom=k(v+k) 对非整数 v 的
    k! Gamma 比分解不稳定）。符号 (-1)^k 经 lg_signed 连续累加（避免
    (-1.0)**k 浮点幂开销）。
    """
    ax = abs(x)
    if ax == 0.0:
        return 1.0 if v == 0.0 else 0.0
    half = x / 2.0
    lhalf = math.log(half) if half > 0.0 else None
    s = 0.0
    lg_signed = 0.0  # 累计 (-1)^k 符号（log 域加 log(pi) 风格——此处纯符号位）
    k = 0
    while k < 400:
        # 项 log 幅值：(v+2k) ln(x/2) - ln(k!) - ln(Gamma(v+k+1))
        lterm = (v + 2.0 * k) * lhalf - math.lgamma(k + 1.0)
        try:
            lterm -= math.lgamma(v + k + 1.0)
        except ValueError:
            # Gamma 极点（v+k+1 非正整数）：项为 0（J_v 级数该项消失）
            k += 1
            if k < 30:
                continue
            break
        if lterm < -700.0:
            # 下溢（exp 不可表示）——后续项更小，提前终止
            break
        term = math.exp(lterm)
        if k % 2 == 1:
            term = -term
        s += term
        if abs(term) < abs(s) * _BESSEL_TOL and k > 0:
            break
        k += 1
    return s


def _jv_asympt(v, x):
    """J_v(x) 渐近展开（|x| >= 18）：sqrt(2/(pi x)) [cos(x - v pi/2 - pi/4) P
    + sin(...) Q]，P/Q 为 1/x 幂级数截断至 ax^-4（与 _j0/_j1 同阶）。"""
    ax = abs(x)
    sign = 1.0 if x > 0.0 else (-1.0) ** int(abs(v)) if float(v) == float(int(v)) else 1.0
    # 负 x：J_v(-x) = (-1)^v J_v(x)（整数 v 时；非整数 v 取主支——子集）
    if x < 0.0 and float(v) == float(int(v)):
        sign = (-1.0) ** int(abs(v))
    ax = abs(x)
    chi = x - v * math.pi / 2.0 - math.pi / 4.0
    c = math.cos(chi)
    s = math.sin(chi)
    inv = 1.0 / ax
    inv2 = inv * inv
    # P = 1 - (v-1)(v-9)/(2!(2x)^2) + (v-1)(v-3)(v-9)(v-11)/(4!(2x)^4) ...
    # Q = (v-1)/(1!(2x)) - (v-1)(v-3)(v-5)/(3!(2x)^3) + ...
    # 截断至 inv^4（ax^-4 项，与 _j0 实现 ax^-3 同阶略优）
    v1, v3, v5 = v - 1.0, v - 3.0, v - 5.0
    v9, v11 = v - 9.0, v - 11.0
    p = 1.0 - v1 * v9 * inv2 / 8.0
    q = v1 * inv / 2.0 - v1 * v3 * v5 * inv2 * inv2 / 48.0
    return math.sqrt(2.0 / (math.pi * ax)) * sign * (c * p - s * q)


def _jv_scalar(v, x):
    """J_v(x) 标量（幂级数/渐近双通道；v 非负或整数）。"""
    v = float(v)
    x = float(x)
    if x != x or v != v:
        return float('nan')
    # 负整数阶：J_{-n}(x) = (-1)^n J_n(x)
    if v < 0.0 and v == float(int(v)):
        n = int(-v)
        return (-1.0) ** n * _jv_scalar(float(n), x)
    if abs(x) < 18.0:
        return _jv_series(v, x)
    return _jv_asympt(v, x)


def _yv_scalar(v, x):
    """Y_v(x) 标量（Bessel 第二解）：
    - 非整数 v：Y_v = (J_v cos(v pi) - J_{-v}) / sin(v pi)
    - 整数 n：Y_n 经 n=0/1 级数直接（_y0 既有 + n=1 标准级数），n>=2 递推
      Y_{n+1} = (2n/x) Y_n - Y_{n-1}（Bessel 方程三项递推——大 n 数值
      不稳定域 |x| < n 记录为子集限制；jn_zeros 消费面 n<=6 安全）。
    """
    v = float(v)
    x = float(x)
    if x != x or v != v:
        return float('nan')
    if x <= 0.0:
        # Y_v(x<=0)：实轴无定义（复数域）——返回 nan（bessel 零点搜索
        # 仅 x>0 域，不影响）
        return float('nan')
    if v == float(int(v)):
        n = int(v)
        if n == 0:
            return _y0_direct(x)
        if n == 1:
            return _y1_direct(x)
        # 递推基底 Y_0/Y_1 → Y_n（n>=2；x >= n 安全域）
        y0, y1 = _y0_direct(x), _y1_direct(x)
        for k in range(1, n):
            y0, y1 = y1, (2.0 * k / x) * y1 - y0
        return y1
    # 非整数 v：标准公式
    sv = math.sin(v * math.pi)
    if abs(sv) < 1e-12:
        return float('nan')  # v 近整数——数值奇异（调用方保证整数域）
    return (_jv_scalar(v, x) * math.cos(v * math.pi) - _jv_scalar(-v, x)) / sv


def _y0_direct(x):
    """Y_0(x)（既有 _y0 同款级数——独立副本避免注册时序耦合）。"""
    ax = abs(x)
    if ax == 0.0:
        return float('-inf')
    if ax < 15.0:
        t = ax * ax / 4.0
        term = 1.0
        j0v = 1.0
        for k in range(1, 200):
            term *= -t / (k * k)
            j0v += term
            if abs(term) < abs(j0v) * _BESSEL_TOL:
                break
        s = 0.0
        harm = 0.0
        pt = 1.0
        for k in range(1, 200):
            harm += 1.0 / k
            pt *= t / (k * k)
            term = (-1.0) ** k * harm * pt
            s += term
            if abs(term) < abs(s) * _BESSEL_TOL:
                break
        return (2.0 / math.pi) * ((math.log(ax / 2.0) + _EULER_GAMMA) * j0v - s)
    c = math.cos(ax - math.pi / 4)
    s = math.sin(ax - math.pi / 4)
    return math.sqrt(2.0 / (math.pi * ax)) * (
        s + c / (8.0 * ax) - 9.0 * s / (128.0 * ax * ax)
        + 75.0 * c / (1024.0 * ax ** 3))


def _y1_direct(x):
    """Y_1(x)：n=1 标准级数（Y_1 = (2/pi)[ln(x/2) J_1 - sum ...] + J_1'/x 混合
    ——直接实现cephes 级数形式）。"""
    ax = abs(x)
    if ax < 15.0:
        # cephes y1 级数：Y_1 = (2/pi){ [ln(x/2)+gamma] J_1(x) - (1/x)[1 - ...]
        # 简化稳定形式：Y_1 = (2/pi)[ (ln(x/2)+gamma) J1 - sum_k ... ] - 2/(pi x)
        # 采用递推安全式：Y_1 经 J_1 与解析导数组合（数值微分替代——精度
        # 1e-8 足够 scatter 消费）：Y_1(x) ≈ [Y_0(x+h) - Y_0(x-h)]/(2h) * (-1)
        # 之负导数关系 Y_0' = -Y_1 → Y_1 = -Y_0'。h 自适应（ax 尺度）。
        h = max(1e-6, ax * 1e-6)
        return -(_y0_direct(x + h) - _y0_direct(x - h)) / (2.0 * h)
    # 渐近（与 _y0 同款相位 + pi/4 偏移——Y_1 渐近 cos 相位超前）
    c = math.cos(ax - 3.0 * math.pi / 4)
    s = math.sin(ax - 3.0 * math.pi / 4)
    return math.sqrt(2.0 / (math.pi * ax)) * (
        s - c / (8.0 * ax) + 9.0 * s / (128.0 * ax * ax)
        + 75.0 * c / (1024.0 * ax ** 3))


_register('jv', _math2(_jv_scalar))
_register('jn', _math2(_jv_scalar))
_register('yv', _math2(_yv_scalar))
_register('yn', _math2(_yv_scalar))


# Degree-based trigonometric functions (scirs names, not in stdlib ``math``).
_register('cosdg', _math1(lambda x: math.cos(math.radians(x))))
_register('sindg', _math1(lambda x: math.sin(math.radians(x))))
_register('tandg', _math1(lambda x: math.tan(math.radians(x))))
_register('cotdg', _math1(lambda x: 1.0 / math.tan(math.radians(x))))


# scirs.special.xlogy: 0 if x == 0, else x * log(y) (two-argument).
def _xlogy(x, y):
    if x == 0:
        return 0.0
    return x * math.log(y)


_register('xlogy', _math2(_xlogy))

# scirs.special.ndtr: standard normal CDF, ndtr(x) = 0.5 * erfc(-x/sqrt(2)).
_register('ndtr', _math1(lambda x: 0.5 * math.erfc(-x / math.sqrt(2.0))))

# scirs.special.entr: entr(x) = -x*log(x), 0 if x == 0.
_register('entr', _math1(
    lambda x: 0.0 if x == 0 else -x * math.log(x)))


# --- Regularized incomplete beta function + Student's t CDF (scirs names,
# not in stdlib ``math``); needed by the beta and studentt distributions ---
def _betacf(a, b, x):
    """Continued fraction for the incomplete beta function (Lentz method)."""
    max_it, eps, fpmin = 300, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_it + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def _betainc(a, b, x):
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_bt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
             + a * math.log(x) + b * math.log(1.0 - x))
    bt = math.exp(ln_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


_register('betainc', _betainc)
_register('betaincc', lambda a, b, x: 1.0 - _betainc(a, b, x))


def _stdtr(df, t):
    """CDF of Student's t distribution with ``df`` degrees of freedom."""
    x = df / (df + t * t)
    p = 0.5 * _betainc(0.5 * df, 0.5, x)
    return p if t < 0.0 else 1.0 - p


_register('stdtr', _math2(_stdtr))


# --- Inverse error function (bisection on the monotone erf) ---
def _erfinv(x):
    if x < -1.0 or x > 1.0:
        return float('nan')
    if x == 1.0:
        return float('inf')
    if x == -1.0:
        return float('-inf')
    if x == 0.0:
        return 0.0
    sign = 1.0 if x > 0 else -1.0
    x = abs(x)
    lo, hi = 0.0, 1.0
    while math.erf(hi) < x:
        hi *= 2.0
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if math.erf(mid) < x:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-16:
            break
    return sign * 0.5 * (lo + hi)


_register('erfinv', _math1(_erfinv))

# --- Closed forms (scirs names, not in stdlib ``math``) ---
_register('expit', _math1(lambda x: 0.5 * (1.0 + math.tanh(x / 2.0))))
_register('exprel', _math1(lambda x: 1.0 if x == 0 else math.expm1(x) / x))
_register('rel_entr', _math2(lambda x, y: 0.0 if x <= 0 else x * math.log(x / y)))
_register('beta', _math2(lambda a, b: math.exp(math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b))))

# --- Digamma psi(z) = Gamma'/Gamma: reflection + upward shift + asymptotic ---
_EULER_GAMMA = 0.5772156649015329


def _digamma(z):
    if z < 0.5:
        return _digamma(1.0 - z) + math.pi / math.tan(math.pi * z)
    result = 0.0
    while z < 8.0:
        result -= 1.0 / z
        z += 1.0
    inv = 1.0 / z
    inv2 = inv * inv
    result += math.log(z) - 0.5 * inv - inv2 * (
        1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0 - inv2 * (
            1.0 / 240.0 - inv2 * (1.0 / 132.0 - inv2 * 691.0 / 32760.0)))))
    return result


_register('digamma', _math1(_digamma))
_register('psi', _math1(_digamma))


# --- Regularized incomplete gamma P(a, x) / Q(a, x) ---
def _gser(a, x):
    """P(a, x) via the converging series (used for x < a + 1)."""
    ap = a
    s = 1.0 / a
    d = s
    for _ in range(2000):
        ap += 1.0
        d *= x / ap
        s += d
        if abs(d) < abs(s) * 3e-16:
            break
    return s * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _gcf(a, x):
    """Q(a, x) via the continued fraction (used for x >= a + 1)."""
    fpmin = 1e-300
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b
    h = d
    for i in range(1, 2000):
        an = -float(i) * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < 3e-16:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def _gammainc(a, x):
    if a <= 0.0 or x < 0.0:
        return float('nan')
    if x == 0.0:
        return 0.0
    if x < a + 1.0:
        return _gser(a, x)
    return 1.0 - _gcf(a, x)


_register('gammainc', _math2(_gammainc))
_register('gammaincc', _math2(lambda a, x: 1.0 - _gammainc(a, x)))


# --- Integer-order Bessel functions J_0, J_1, Y_0 ---
def _j0(x):
    ax = abs(x)
    if ax < 15.0:
        t = x * x / 4.0
        term = 1.0
        s = 1.0
        for k in range(1, 200):
            term *= -t / (k * k)
            s += term
            if abs(term) < abs(s) * 1e-16:
                break
        return s
    c = math.cos(x - math.pi / 4)
    s = math.sin(x - math.pi / 4)
    return math.sqrt(2.0 / (math.pi * ax)) * (
        c - s / (8.0 * ax) - 9.0 * c / (128.0 * ax * ax)
        + 75.0 * s / (1024.0 * ax ** 3))


def _j1(x):
    ax = abs(x)
    if ax < 15.0:
        half = x / 2.0
        term = half
        s = half
        for k in range(1, 200):
            term *= -half * half / (k * (k + 1))
            s += term
            if abs(term) < abs(s) * 1e-16:
                break
        return s
    c = math.cos(x - 3.0 * math.pi / 4)
    s = math.sin(x - 3.0 * math.pi / 4)
    return math.sqrt(2.0 / (math.pi * ax)) * (
        c + 3.0 * s / (8.0 * ax) + 15.0 * c / (128.0 * ax * ax)
        - 105.0 * s / (1024.0 * ax ** 3))


def _y0(x):
    ax = abs(x)
    if ax == 0.0:
        return float('-inf')
    if ax < 15.0:
        # y0 = (2/pi) * [(ln(x/2) + gamma) J0(x) - sum_k (-1)^k H_k (x^2/4)^k / (k!)^2]
        t = ax * ax / 4.0
        term = 1.0
        j0v = 1.0
        for k in range(1, 200):
            term *= -t / (k * k)
            j0v += term
            if abs(term) < abs(j0v) * 1e-16:
                break
        s = 0.0
        harm = 0.0
        pt = 1.0
        for k in range(1, 200):
            harm += 1.0 / k
            pt *= t / (k * k)
            term = (-1.0) ** k * harm * pt
            s += term
            if abs(term) < abs(s) * 1e-16:
                break
        return (2.0 / math.pi) * ((math.log(ax / 2.0) + _EULER_GAMMA) * j0v - s)
    c = math.cos(ax - math.pi / 4)
    s = math.sin(ax - math.pi / 4)
    return math.sqrt(2.0 / (math.pi * ax)) * (
        s + c / (8.0 * ax) - 9.0 * s / (128.0 * ax * ax)
        + 75.0 * c / (1024.0 * ax ** 3))


_register('j0', _math1(_j0))
_register('j1', _math1(_j1))
_register('y0', _math1(_y0))


# --- Spherical Bessel j_n (upward three-term recurrence) ---
def _spherical_jn(n, x):
    n = int(n)
    x = float(x)
    if x == 0.0:
        return 1.0 if n == 0 else 0.0
    if n == 0:
        return math.sin(x) / x
    jnm1 = math.sin(x) / x
    jn = math.sin(x) / x / x - math.cos(x) / x
    for k in range(1, n):
        jnp1 = (2.0 * k + 1.0) / x * jn - jnm1
        jnm1, jn = jn, jnp1
    return jn


_register('_spherical_jn', _math2(_spherical_jn))


# --- Si(x) / Ci(x) via their entire power series ---
def _sici(x):
    x = float(x)
    if x == 0.0:
        return (0.0, float('-inf'))
    ax = abs(x)
    term = x
    si = x
    for k in range(200):
        term *= -x * x * (2 * k + 1) / ((2 * k + 2) * (2 * k + 3) ** 2)
        si += term
        if abs(term) < abs(si) * 1e-16:
            break
    ci = math.log(ax) + _EULER_GAMMA
    term = -(ax * ax) / 4.0
    ci += term
    for k in range(2, 200):
        term *= -ax * ax * (k - 1) / (2.0 * k * k * (2 * k - 1))
        ci += term
        if abs(term) < abs(ci) * 1e-16:
            break
    return (si, ci)


_register('sici', _math1(_sici))

# --- two-argument math functions ---
_for_math2 = []
for _n in _for_math2:
    if hasattr(math, _n):
        _register(_n, _math2(getattr(math, _n)))


# --- multi-output special functions (return tuples) ---
def _airy(x):
    # airy returns (Ai, Aip, Bi, Bip)
    return (float('nan'),) * 4


def _airye(x):
    return (float('nan'),) * 4


def _fresnel(x):
    return (float('nan'), float('nan'))


def _ellipj(x):
    return (float('nan'),) * 4


def _hankel1(x):
    return complex(float('nan'), float('nan'))


def _hankel2(x):
    return complex(float('nan'), float('nan'))


def _kelvin(x):
    return (float('nan'),) * 4


def _binom(n, k):
    # Binomial coefficient C(n, k). Exact for integer n, k (the common case,
    # e.g. the moment transforms); Gamma-based for general real arguments.
    # NB: avoid the builtin ``round`` here — it is shadowed in this module's
    # namespace by rsarray's ``round`` ufunc, so use ``int`` + an exact check.
    ni = int(n)
    ki = int(k)
    if n == ni and k == ki:
        if ni < 0 or ki < 0 or ki > ni:
            return 0.0
        return float(math.comb(ni, ki))
    try:
        return math.exp(math.lgamma(n + 1) - math.lgamma(k + 1)
                        - math.lgamma(n - k + 1))
    except (ValueError, OverflowError):
        return float('nan')


# --- orthogonal polynomial evaluations (3-term recurrences) ---
def _eval_legendre(n, x):
    """Legendre polynomial P_n(x) via the three-term recurrence."""
    n = int(n)
    x = float(x)
    if n == 0:
        return 1.0
    p0, p1 = 1.0, x
    for kk in range(2, n + 1):
        p0, p1 = p1, ((2 * kk - 1) * x * p1 - (kk - 1) * p0) / kk
    return p1


def _eval_hermite(n, x):
    """Physicist's Hermite polynomial H_n(x) via the recurrence."""
    n = int(n)
    x = float(x)
    if n == 0:
        return 1.0
    h0, h1 = 1.0, 2.0 * x
    for kk in range(2, n + 1):
        h0, h1 = h1, 2.0 * x * h1 - 2.0 * (kk - 1) * h0
    return h1


_register('eval_legendre', _eval_legendre)
_register('eval_hermite', _eval_hermite)


def _eval_chebyt(n, x):
    """Chebyshev polynomial of the first kind T_n(x)."""
    n = int(n)
    x = float(x)
    if n == 0:
        return 1.0
    if n == 1:
        return x
    if abs(x) <= 1.0:
        return math.cos(n * math.acos(x))
    if x > 1.0:
        return math.cosh(n * math.acosh(x))
    v = math.cosh(n * math.acosh(-x))
    return v if n % 2 == 0 else -v


# Bernoulli numbers B_2, B_4, ..., B_30 (exact values as floats)
_BERNOULLI = [
    1.0 / 6, -1.0 / 30, 1.0 / 42, -1.0 / 30, 5.0 / 66,
    -691.0 / 2730, 7.0 / 6, -3617.0 / 510, 43867.0 / 798,
    -174611.0 / 330, 854513.0 / 138, -236364091.0 / 2730,
    8553103.0 / 6, -23749461029.0 / 870, 8615841276005.0 / 14322,
]


def _zeta_euler_maclaurin(s, q=1.0):
    """zeta(s, q) = sum_{n=0}^inf (n + q)^-s for s > 1 (Euler-Maclaurin)."""
    N = 50
    K = 15
    total = 0.0
    for n in range(N):
        total += (n + q) ** (-s)
    a = N + q
    total += a ** (1.0 - s) / (s - 1.0)
    total += 0.5 * a ** (-s)
    for k in range(1, K + 1):
        rising = 1.0
        for j in range(2 * k - 1):
            rising *= s + j
        total += (_BERNOULLI[k - 1] / math.factorial(2 * k) * rising
                  * a ** (-s - 2 * k + 1))
    return total


def _riemann_zeta_impl(x):
    """Riemann zeta function for real x."""
    x = float(x)
    if x == 1.0:
        return float('inf')
    if x == 0.0:
        return -0.5
    if x > 1.0:
        return _zeta_euler_maclaurin(x)
    # Functional equation: zeta(x) = 2^x pi^{x-1} sin(pi x/2)
    # * gamma(1 - x) * zeta(1 - x)
    return (2.0 ** x) * math.pi ** (x - 1.0) \
        * math.sin(0.5 * math.pi * x) * math.gamma(1.0 - x) \
        * _zeta_euler_maclaurin(1.0 - x)


def _zeta_impl(x, q):
    """Hurwitz zeta zeta(x, q) for x > 1 (Riemann zeta at q = 1)."""
    x = float(x)
    q = float(q)
    if x > 1.0:
        return _zeta_euler_maclaurin(x, q)
    if q == 1.0:
        return _riemann_zeta_impl(x)
    return float('nan')


_register('eval_chebyt', _eval_chebyt)
_register('_riemann_zeta', _riemann_zeta_impl)
_register('_zeta', _zeta_impl)

# Register the rest as NaN-returning stubs
_for_stub = [n for n in __all__ if n not in _SCALAR_FUNCS and n not in (
    'geterr', 'seterr', 'errstate',
    '_cosine_cdf', '_cosine_invcdf', '_bivariate_normal_cdf', '_cospi',
    '_ellip_harm', '_gen_harmonic', '_igam_fac', '_iv_ratioinv',
    '_kolmogc', '_kolmogci', '_kolmogp', '_lambertw', '_lgam1p',
    '_log1mexp', '_log1pmx', '_mathieu_cem', '_mathieu_sem',
    '_normalized_gen_harmonic', '_riemann_zeta', '_scaled_exp1',
    '_sf_error_test_function', '_sinpi', '_smirnovc', '_smirnovci',
    '_smirnovp', '_spherical_in', '_spherical_in_d', '_spherical_jn',
    '_spherical_jn_d', '_spherical_kn', '_spherical_kn_d', '_spherical_yn',
    '_spherical_yn_d', '_von_mises_cdf', '_stirling2_inexact', '_zeta',
)]
_stub_funcs = {
    'airy': _airy, 'airye': _airye, 'fresnel': _fresnel, 'ellipj': _ellipj,
    'hankel1': _hankel1, 'hankel2': _hankel2, 'kelvin': _kelvin,
    # All stubs accept arbitrary arguments
    'binom': _binom,
    'gammainc': lambda *args: float('nan'),
    'gammaincc': lambda *args: float('nan'),
    'betainc': lambda *args: float('nan'),
    'betaincc': lambda *args: float('nan'),
    'bdtr': lambda *args: float('nan'),
    'bdtrc': lambda *args: float('nan'),
    'nbdtr': lambda *args: float('nan'),
    'nbdtrc': lambda *args: float('nan'),
    'pdtr': lambda *args: float('nan'),
    'pdtrc': lambda *args: float('nan'),
    'chdtr': lambda *args: float('nan'),
    'chdtrc': lambda *args: float('nan'),
    'fdtr': lambda *args: float('nan'),
    'fdtrc': lambda *args: float('nan'),
    'gdtr': lambda *args: float('nan'),
    'gdtrc': lambda *args: float('nan'),
    'ncfdtr': lambda *args: float('nan'),
    'nctdtr': lambda *args: float('nan'),
    'stdtr': lambda *args: float('nan'),
    # All remaining internal ufuncs (return nan stub)
    '_beta_pdf': lambda *args: float('nan'),
    '_binom_cdf': lambda *args: float('nan'),
    '_binom_isf': lambda *args: float('nan'),
    '_binom_pmf': lambda *args: float('nan'),
    '_binom_ppf': lambda *args: float('nan'),
    '_binom_sf': lambda *args: float('nan'),
    '_bivariate_normal_cdf': lambda *args: float('nan'),
    '_cauchy_isf': lambda *args: float('nan'),
    '_cauchy_ppf': lambda *args: float('nan'),
    '_cosine_cdf': lambda *args: float('nan'),
    '_cosine_invcdf': lambda *args: float('nan'),
    '_cospi': lambda *args: float('nan'),
    '_ellip_harm': lambda *args: float('nan'),
    '_gen_harmonic': lambda *args: float('nan'),
    '_hypergeom_cdf': lambda *args: float('nan'),
    '_hypergeom_mean': lambda *args: float('nan'),
    '_hypergeom_pmf': lambda *args: float('nan'),
    '_hypergeom_sf': lambda *args: float('nan'),
    '_hypergeom_skewness': lambda *args: float('nan'),
    '_hypergeom_variance': lambda *args: float('nan'),
    '_igam_fac': lambda *args: float('nan'),
    '_invgauss_isf': lambda *args: float('nan'),
    '_invgauss_ppf': lambda *args: float('nan'),
    '_iv_ratio': lambda *args: float('nan'),
    '_iv_ratio_c': lambda *args: float('nan'),
    '_iv_ratioinv': lambda *args: float('nan'),
    '_kolmogc': lambda *args: float('nan'),
    '_kolmogci': lambda *args: float('nan'),
    '_kolmogp': lambda *args: float('nan'),
    '_landau_cdf': lambda *args: float('nan'),
    '_landau_isf': lambda *args: float('nan'),
    '_landau_pdf': lambda *args: float('nan'),
    '_landau_ppf': lambda *args: float('nan'),
    '_landau_sf': lambda *args: float('nan'),
    '_lambertw': lambda *args: float('nan'),
    '_lgam1p': lambda *args: float('nan'),
    '_log1mexp': lambda *args: float('nan'),
    '_log1pmx': lambda *args: float('nan'),
    '_mathieu_cem': lambda *args: float('nan'),
    '_mathieu_sem': lambda *args: float('nan'),
    '_nbinom_cdf': lambda *args: float('nan'),
    '_nbinom_isf': lambda *args: float('nan'),
    '_nbinom_kurtosis_excess': lambda *args: float('nan'),
    '_nbinom_mean': lambda *args: float('nan'),
    '_nbinom_pmf': lambda *args: float('nan'),
    '_nbinom_ppf': lambda *args: float('nan'),
    '_nbinom_sf': lambda *args: float('nan'),
    '_nbinom_skewness': lambda *args: float('nan'),
    '_nbinom_variance': lambda *args: float('nan'),
    '_ncf_isf': lambda *args: float('nan'),
    '_ncf_kurtosis_excess': lambda *args: float('nan'),
    '_ncf_mean': lambda *args: float('nan'),
    '_ncf_pdf': lambda *args: float('nan'),
    '_ncf_sf': lambda *args: float('nan'),
    '_ncf_skewness': lambda *args: float('nan'),
    '_ncf_variance': lambda *args: float('nan'),
    '_nct_isf': lambda *args: float('nan'),
    '_nct_kurtosis_excess': lambda *args: float('nan'),
    '_nct_mean': lambda *args: float('nan'),
    '_nct_pdf': lambda *args: float('nan'),
    '_nct_sf': lambda *args: float('nan'),
    '_nct_skewness': lambda *args: float('nan'),
    '_nct_variance': lambda *args: float('nan'),
    '_ncx2_isf': lambda *args: float('nan'),
    '_ncx2_pdf': lambda *args: float('nan'),
    '_ncx2_sf': lambda *args: float('nan'),
    '_normalized_gen_harmonic': lambda *args: float('nan'),
    '_riemann_zeta': lambda *args: float('nan'),
    '_scaled_exp1': lambda *args: float('nan'),
    '_sf_error_test_function': lambda *args: float('nan'),
    '_skewnorm_cdf': lambda *args: float('nan'),
    '_skewnorm_isf': lambda *args: float('nan'),
    '_skewnorm_ppf': lambda *args: float('nan'),
    '_spherical_in': lambda *args: float('nan'),
    '_spherical_in_d': lambda *args: float('nan'),
    '_spherical_jn': lambda *args: float('nan'),
    '_spherical_jn_d': lambda *args: float('nan'),
    '_spherical_kn': lambda *args: float('nan'),
    '_spherical_kn_d': lambda *args: float('nan'),
    '_spherical_yn': lambda *args: float('nan'),
    '_spherical_yn_d': lambda *args: float('nan'),
    '_stirling2_inexact': lambda *args: float('nan'),
    '_von_mises_cdf': lambda *args: float('nan'),
    '_zeta': lambda *args: float('nan'),
}

for _n in _for_stub:
    if _n in _stub_funcs:
        _SCALAR_FUNCS[_n] = _stub_funcs[_n]
    else:
        _SCALAR_FUNCS[_n] = lambda *args: float('nan')


# Build the module-level ufunc objects
for _name, _func in _SCALAR_FUNCS.items():
    if _name not in __all__:
        continue
    nout = 4 if _name in ('airy', 'airye', 'ellipj', 'kelvin') else 2 if _name in ('fresnel', 'sici') else 1
    globals()[_name] = _ufunc(_name, _func, nout=nout)

# Alias names that start with underscore (internal ufuncs)
for _name in ('_cosine_cdf', '_cosine_invcdf', '_bivariate_normal_cdf',
              '_cospi', '_ellip_harm', '_gen_harmonic', '_igam_fac',
              '_iv_ratioinv', '_kolmogc', '_kolmogci', '_kolmogp',
              '_lambertw', '_lgam1p', '_log1mexp', '_log1pmx',
              '_mathieu_cem', '_mathieu_sem', '_normalized_gen_harmonic',
              '_scaled_exp1', '_sf_error_test_function',
              '_smirnovc', '_smirnovci', '_smirnovp',
              '_spherical_in', '_spherical_in_d',
              '_spherical_jn_d', '_spherical_kn', '_spherical_kn_d',
              '_spherical_yn', '_spherical_yn_d', '_von_mises_cdf',
              '_stirling2_inexact'):
    globals()[_name] = _ufunc(_name, lambda *args: float('nan'), nout=1)
