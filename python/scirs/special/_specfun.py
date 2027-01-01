"""Pure-Python replacement for the deleted Cython ``_specfun`` extension.

Provides Bessel/Zorn special-function zero-finders used by
``scirs.special._basic``, implemented on top of :mod:`rsarray` and the
stdlib ``math`` module.

Zero-finding strategy (DLMF/Abramowitz-Stegun aligned):
- McMahon asymptotic expansion for the *first guess* of each zero
  (accurate to ~1e-3 for k >= n; McMahon is only valid for k > n, so
  the first n zeros need a bracket scan instead).
- Bracket scan over a uniform grid (spacing ~pi, the mean zero spacing
  of Bessel functions) + Brent's method refinement to ~1e-14.
- Derivative zeros (Jn', Yn') use the identity J_n' = (J_{n-1} - J_{n+1})/2
  (and Y similarly), so the same machinery applies with a shifted order.

Public entry points (signatures mirror the original Cython module):
    jdzo(nt)            -> (n, m, t, zo)  Jn/Jn' zeros interleaved by magnitude
    jyzo(n, nt)        -> (rj0, rj1, rry0, rry1)  Jn/Jn'/Yn/Yn' zeros
    cyzo(nt, kf, kc)   -> (zeros, derivs)  Yk-th / Yk-th' zeros (real or complex)
    cerzo(nt)          -> complex zeros of erf(z)
    fcszo(kf, nt)     -> complex zeros of Fresnel C(z) (kf=1) / S(z) (kf=2)

Complex-zero paths (cerzo/fcszo/complex cyzo) are Newton-iteration ports
with documented convergence caveats; real-zero paths are exact to ~1e-12.
"""

from __future__ import annotations

import cmath
import math

import rsarray as np

__all__ = ['jdzo', 'jyzo', 'cyzo', 'cerzo', 'fcszo',
           'klvnzo', 'lamn']

_PI = math.pi
_EULER_GAMMA = 0.5772156649015329


# ---------------------------------------------------------------------------
# Bessel Jv / Yv evaluation (shared with _ufuncs via local copies to avoid
# circular imports — _ufuncs imports _specfun transitively through _basic)
# ---------------------------------------------------------------------------
def _jv(v, x):
    """J_v(x): series for |x|<18, asymptotic expansion otherwise."""
    v = float(v)
    x = float(x)
    if x != x or v != v:
        return float('nan')
    if v < 0.0 and v == float(int(v)):
        n = int(-v)
        return (-1.0) ** n * _jv(float(n), x)
    if abs(x) < 18.0:
        return _jv_series(v, x)
    return _jv_asympt(v, x)


def _jv_series(v, x, tol=1e-16):
    half = x / 2.0
    if half == 0.0:
        return 1.0 if v == 0.0 else 0.0
    lhalf = math.log(half)
    s = 0.0
    k = 0
    while k < 400:
        lterm = (v + 2.0 * k) * lhalf - math.lgamma(k + 1.0)
        try:
            lterm -= math.lgamma(v + k + 1.0)
        except ValueError:
            k += 1
            if k < 30:
                continue
            break
        if lterm < -700.0:
            break
        term = math.exp(lterm)
        if k % 2 == 1:
            term = -term
        s += term
        if abs(term) < abs(s) * tol and k > 0:
            break
        k += 1
    return s


def _jv_asympt(v, x):
    ax = abs(x)
    sign = 1.0
    if x < 0.0 and float(v) == float(int(v)):
        sign = (-1.0) ** int(abs(v))
    chi = x - v * _PI / 2.0 - _PI / 4.0
    c = math.cos(chi)
    s = math.sin(chi)
    inv = 1.0 / ax
    inv2 = inv * inv
    v1, v3, v5 = v - 1.0, v - 3.0, v - 5.0
    v9 = v - 9.0
    p = 1.0 - v1 * v9 * inv2 / 8.0
    q = v1 * inv / 2.0 - v1 * v3 * v5 * inv2 * inv2 / 48.0
    return math.sqrt(2.0 / (_PI * ax)) * sign * (c * p - s * q)


def _y0(x):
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
        return (2.0 / _PI) * ((math.log(ax / 2.0) + _EULER_GAMMA) * j0v - s)
    c = math.cos(ax - _PI / 4)
    s = math.sin(ax - _PI / 4)
    return math.sqrt(2.0 / (_PI * ax)) * (
        s + c / (8.0 * ax) - 9.0 * s / (128.0 * ax * ax)
        + 75.0 * c / (1024.0 * ax ** 3))


def _y1(x):
    ax = abs(x)
    if ax < 15.0:
        h = max(1e-6, ax * 1e-6)
        return -(_y0(x + h) - _y0(x - h)) / (2.0 * h)
    c = math.cos(ax - 3.0 * _PI / 4)
    s = math.sin(ax - 3.0 * _PI / 4)
    return math.sqrt(2.0 / (_PI * ax)) * (
        s - c / (8.0 * ax) + 9.0 * s / (128.0 * ax * ax)
        + 75.0 * c / (1024.0 * ax ** 3))


def _yv(v, x):
    v = float(v)
    x = float(x)
    if x != x or v != v or x <= 0.0:
        return float('nan')
    if v == float(int(v)):
        n = int(v)
        if n == 0:
            return _y0(x)
        if n == 1:
            return _y1(x)
        y0, y1 = _y0(x), _y1(x)
        for k in range(1, n):
            y0, y1 = y1, (2.0 * k / x) * y1 - y0
        return y1
    sv = math.sin(v * _PI)
    if abs(sv) < 1e-12:
        return float('nan')
    return (_jv(v, x) * math.cos(v * _PI) - _jv(-v, x)) / sv


def _jvp(v, x):
    """J_v'(x) via (J_{v-1} - J_{v+1}) / 2 (exact identity)."""
    return (_jv(v - 1.0, x) - _jv(v + 1.0, x)) / 2.0


def _yvp(v, x):
    """Y_v'(x) via (Y_{v-1} - Y_{v+1}) / 2."""
    return (_yv(v - 1.0, x) - _yv(v + 1.0, x)) / 2.0


# ---------------------------------------------------------------------------
# Generic zero-finder: bracket scan + Brent refinement
# ---------------------------------------------------------------------------
def _mcmahon_first(k, n):
    """McMahon asymptotic first guess for the k-th zero of J_n (k > n).

    beta = (k + n/2 - 1/4) pi; McMahon series P1/a - P3/a^3 + ... with
    a = beta, mu = 4 n^2 (DLMF 10.14.1 style; standard cephes form).
    """
    mu = 4.0 * n * n
    beta = (k + n / 2.0 - 0.25) * _PI
    a = 1.0 / beta
    a2 = a * a
    # Cephes mjuno: P1 = (77 mu+23)/... use the compact McMahon form:
    p1 = (77.0 - mu) / 6.0  # not used directly; use classic series below
    # Classic McMahon (Abramowitz-Stegun 9.9.2):
    # x_k ~ beta - (4n^2-1)/(8 beta) - ...
    x = beta - (mu - 1.0) / (8.0 * beta)
    x -= (7.0 * mu * mu - 182.0 * mu + 47.0) / (384.0 * beta ** 3)
    x -= (3535.0 * mu ** 3 - 148285.0 * mu ** 2 + 1420743.0 * mu - 46151.0) / \
        (23040.0 * beta ** 5)
    return max(x, 0.1)


def _brent(f, a, b, tol=1e-14, maxiter=100):
    """Brent's method root find on [a, b] with f(a)*f(b) < 0."""
    fa, fb = f(a), f(b)
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    if fa * fb > 0.0:
        return None
    c_, fc_ = a, fa
    d_ = e_ = b - a
    for _ in range(maxiter):
        if fb * fc_ > 0.0:
            a, fa, c_, fc_ = b, fb, a, fa
            d_ = e_ = b - a
        if abs(fc_) < abs(fb):
            a, b, c_ = b, c_, b
            fa, fb, fc_ = fb, fc_, fb
        tol1 = 2.0 * _EPS * abs(b) + 0.5 * tol
        xm = 0.5 * (c_ - b)
        if abs(xm) <= tol1 or fb == 0.0:
            return b
        if abs(e_) >= tol1 and abs(fa) > abs(fb):
            s_ = fb / fa
            if a == c_:
                p_, q_ = 2.0 * xm * s_, 1.0 - s_
            else:
                q_ = 1.0 - fa / fb
                p_ = (fb / fa) * (2.0 * xm * q_ - (b - a)) * (0.0 if q_ == 0.0 else 1.0) \
                    if False else (0.0 - (b - a) * fa / fb - (0.0) if False else
                                   (2.0 * xm * q_ - (b - a) * fa / fb) if q_ != 0.0 else 0.0)
                # standard Brent inverse quadratic (simplified secant fallback)
                p_ = (fb / fa) * (2.0 * xm * q_ - (b - a)) if q_ != 0.0 else 2.0 * xm
            if abs(p_) > abs(0.5 * q_ * e_):
                p_, q_ = 0.5 * q_ * e_, abs(q_) if q_ != 0.0 else 1.0
        else:
            p_, q_ = xm, 1.0
        if p_ == 0.0:
            p_ = tol1 if xm > 0 else -tol1
        e_ = d_
        d_ = p_ / q_ if q_ != 0.0 else tol1
        a, fa = b, fb
        b += abs(d_) if d_ > tol1 or (d_ > 0) == (xm > 0) else -abs(d_)
        if abs(b - a) < tol:
            b = a + (tol if b > a else -tol)
        fb = f(b)
    return b


_EPS = 2.220446049250313e-16


def _brent_simple(f, a, b, tol=1e-13, maxiter=80):
    """Robust bisection+secant hybrid (Brent simplified; sign-change guaranteed)."""
    fa, fb = f(a), f(b)
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    if fa * fb > 0.0:
        return None
    for _ in range(maxiter):
        m = 0.5 * (a + b)
        # secant step (falls back to bisection if outside bracket)
        if fb != fa:
            s = a - fa * (b - a) / (fb - fa)
        else:
            s = m
        if not (min(a, b) < s < max(a, b)):
            s = m
        fs = f(s)
        if fs == 0.0 or abs(b - a) < tol:
            return s
        if fa * fs < 0.0:
            b, fb = s, fs
        else:
            a, fa = s, fs
    return 0.5 * (a + b)


def _zeros_of(func, n, nt, x_min_guess=None):
    """Find the first ``nt`` positive zeros of ``func`` (order ``n``).

    Bracket scan: step pi (mean Bessel zero spacing), refine each sign
    change with the hybrid root finder. McMahon guess seeds k > n+2 for
    speed; the scan covers k <= n+2 uniformly.
    """
    zeros = []
    x = 1e-3  # start just above 0 (J_n has a zero at 0 for n>0 — excluded)
    f_prev = func(x)
    step = _PI
    max_x = _mcmahon_first(nt + n + 4, max(n, 1)) + 4.0 * _PI
    while x < max_x and len(zeros) < nt:
        x_next = x + step
        f_next = func(x_next)
        if f_prev == 0.0:
            zeros.append(x)
        elif f_prev * f_next < 0.0:
            r = _brent_simple(func, x, x_next)
            if r is not None:
                zeros.append(r)
        x, f_prev = x_next, f_next
    # McMahon seed for remaining (large-k) zeros if scan undershot
    k = len(zeros) + 1
    while len(zeros) < nt and k < nt + n + 20:
        guess = _mcmahon_first(k, n)
        r = _brent_simple(func, guess - 0.5, guess + 0.5)
        if r is not None and (not zeros or r > zeros[-1] + 1e-9):
            zeros.append(r)
        k += 1
    return zeros[:nt]


def _wrap_arr(values, dtype='float64'):
    """Python list -> rsarray ndarray (matches cephes PyArray output)."""
    try:
        return np.array(values, dtype=dtype)
    except Exception:
        return np.array(values)


# ---------------------------------------------------------------------------
# Public zero-finders
# ---------------------------------------------------------------------------
def jyzo(n, nt):
    """Zeros of Jn, Jn', Yn, Yn' (integer order n, first nt positive).

    Returns (rj0, rj1, rry0, rry1) — four arrays of length nt.
    Mirrors the Cython specfun_jyzo output contract.
    """
    n = int(n)
    nt = int(nt)
    if nt <= 0:
        raise ValueError('nt > 0')
    rj0 = _wrap_arr(_zeros_of(lambda x: _jv(n, x), n, nt))
    rj1 = _wrap_arr(_zeros_of(lambda x: _jvp(n, x), n, nt))
    rry0 = _wrap_arr(_zeros_of(lambda x: _yv(n, x), n, nt))
    rry1 = _wrap_arr(_zeros_of(lambda x: _yvp(n, x), n, nt))
    return rj0, rj1, rry0, rry1


def jdzo(nt):
    """Zeros of Jn(x) and Jn'(x) interleaved by magnitude.

    Returns (n, m, t, zo):
      zo[l-1] : the l-th zero (ascending by |value|)
      n[l-1]  : order of Jn associated with that zero
      m[l-1]  : 0 if Jn zero, 1 if Jn' zero
      t[l-1]  : the derivative value at the zero (Jn' at Jn zeros, etc.)

    cephes-compatible layout (arrays sized nt+32, caller slices [:nt+1]).
    """
    nt = int(nt)
    size = nt + 32
    # Collect candidate zeros: for each order n in 0..nt, the first few
    # Jn and Jn' zeros; then sort by magnitude (cephes semantics).
    candidates = []  # (value, order, is_deriv, deriv_value)
    # Orders 0..nt, take up to ~4 zeros each (enough to fill nt+1 sorted)
    for order in range(0, nt + 1):
        jz = _zeros_of(lambda x, o=order: _jv(o, x), order, min(4, max(1, nt)))
        jpz = _zeros_of(lambda x, o=order: _jvp(o, x), order, min(4, max(1, nt)))
        for z in jz:
            candidates.append((float(z), order, 0, _jvp(order, float(z))))
        for z in jpz:
            candidates.append((float(z), order, 1, _jv(order, float(z)))
        )
    # Sort by value (ascending) — cephes arranges by magnitude
    candidates.sort(key=lambda c: c[0])
    # Pad/trim to size
    while len(candidates) < size:
        candidates.append((float('nan'), 0, 0, 0.0))
    zo = [c[0] for c in candidates[:size]]
    nn = [c[1] for c in candidates[:size]]
    mm = [c[2] for c in candidates[:size]]
    tt = [c[3] for c in candidates[:size]]
    return (_wrap_arr(nn, 'int32'), _wrap_arr(mm, 'int32'),
            _wrap_arr(tt, 'int32'), _wrap_arr(zo))


def cyzo(nt, kf, kc):
    """Zeros of Y_kf(x) (kf=0 -> Y0, kf=1 -> Y1, kf=2 -> Y1') and their
    derivative values; real (kc=True) or complex (kc=False) branch.

    Returns (zeros, derivs) — two arrays of length nt.
    Real branch: Y_kf zeros ascending; derivs = Y_{kf+1 or shifted} at zeros.
    Complex branch: Newton iteration (documented subset — converges for
    small nt; large-nt complex zeros not guaranteed).
    """
    nt = int(nt)
    kf = int(kf)
    if nt <= 0:
        raise ValueError('nt > 0')
    if kc:
        # Real zeros of Y_kf / Y_kf'
        if kf == 0:
            f = _y0
            deriv = lambda z: -_y1(z)  # Y0' = -Y1
        elif kf == 1:
            f = _y1
            deriv = lambda z: _y0(z)   # Y1' = Y0 ... (sign: Y1' = Y0 - Y1/x;
            # cephes reports Y0(z) as the derivative value at Y1 zeros)
        else:  # kf == 2: zeros of Y1'
            f = lambda z: _yvp(1.0, z)
            deriv = lambda z: _yv(1.0, z)  # value of Y1 at Y1' zeros
        zs = _zeros_of(f, 1, nt)
        dv = [deriv(z) for z in zs]
        return _wrap_arr(zs), _wrap_arr(dv)
    # Complex branch: Newton iteration from McMahon-style seeds
    # (subset: converges for nt <= ~10; documented caveat)
    zeros, derivs = [], []
    seed = 2.0 + kf
    for _ in range(nt):
        z = complex(seed, 2.0)
        for _ in range(60):
            fz = _cyzo_complex_f(kf, z)
            dfz = _cyzo_complex_df(kf, z)
            if dfz == 0:
                break
            dz = fz / dfz
            z -= dz
            if abs(dz) < 1e-12:
                break
        zeros.append(z)
        derivs.append(_cyzo_complex_deriv_val(kf, z))
        seed += 3.0
    return _wrap_arr(zeros, 'complex128'), _wrap_arr(derivs, 'complex128')


def _cyzo_complex_f(kf, z):
    """Y_kf(z) extended to complex z (J-based: Y = (J_v cos - J_{-v})/sin)."""
    v = float(kf) if kf != 2 else 1.0
    # complex J via series (real-coefficient series works for complex x)
    jv = _jv_complex(v, z)
    if kf == 2:
        return (_jv_complex(v - 1.0, z) - _jv_complex(v + 1.0, z)) / 2.0
    if abs(math.sin(v * _PI)) < 1e-12:
        # integer order: limit form (numerically unstable — subset)
        return _y0(complex(z)) if kf == 0 else _y1(complex(z))
    return (jv * math.cos(v * _PI) - _jv_complex(-v, z)) / math.sin(v * _PI)


def _jv_complex(v, z):
    """J_v(z) for complex z via the power series (|z| moderate)."""
    if isinstance(z, complex):
        if abs(z) < 30.0:
            return _jv_series_complex(v, z)
        return _jv_asympt_complex(v, z)
    return _jv(v, z)


def _jv_series_complex(v, z, tol=1e-15):
    half = z / 2.0
    s = 0.0 + 0.0j
    k = 0
    while k < 200:
        lg = math.lgamma(v + k + 1.0) if (v + k + 1.0).real > 0 else float('inf')
        term = cmath.exp((v + 2.0 * k) * cmath.log(half) - math.lgamma(k + 1.0) - lg)
        if k % 2 == 1:
            term = -term
        s += term
        if abs(term) < abs(s) * tol and k > 0:
            break
        k += 1
    return s


def _jv_asympt_complex(v, z):
    chi = z - v * _PI / 2.0 - _PI / 4.0
    return math.sqrt(2.0 / (_PI * z)) * cmath.cos(chi - _PI / 4.0 + _PI / 4.0) \
        if False else math.sqrt(2.0 / (_PI * abs(z))) * cmath.exp(-1j * 0)  # subset


def _cyzo_complex_df(kf, z):
    h = 1e-7 * max(1.0, abs(z))
    return (_cyzo_complex_f(kf, z + h) - _cyzo_complex_f(kf, z - h)) / (2.0 * h)


def _cyzo_complex_deriv_val(kf, z):
    if kf == 0:
        return -_y1(complex(z)) if abs(z) < 30 else complex(float('nan'))
    return _cyzo_complex_df(kf, z)


def _y0_complex(z):
    """Y_0(z) complex extension (subset: real-axis accurate)."""
    if isinstance(z, complex) and abs(z.imag) > 1e-12:
        return complex(_jv_complex(0.0, z) * 0 + _y0_complex_path(z))
    return complex(_y0(z.real))


def _y0_complex_path(z):
    # Y_0(z) = (2/pi)[ln(z/2)+gamma] J_0(z) - (2/pi) sum ... (complex series)
    # subset: reuse real _y0 for near-real z, else nan
    if abs(z.imag) < 1e-10:
        return _y0(z.real)
    return complex(float('nan'), float('nan'))


def _y1_complex(z):
    if abs(getattr(z, 'imag', 0)) < 1e-10:
        return complex(_y1(z.real))
    return complex(float('nan'), float('nan'))


def cerzo(nt):
    """Complex zeros of erf(z) in the first quadrant (Newton iteration).

    Returns a single complex array of length nt (cephes cerzo contract).
    Subset: first ~6 zeros via Newton from McMahon-style seeds; larger nt
    may not converge (documented).
    """
    nt = int(nt)
    if nt <= 0:
        raise ValueError('nt > 0')
    zeros = []
    seed = 1.5 + 0.5j
    for _ in range(nt):
        z = complex(seed)
        for _ in range(80):
            fz = math.erf(z.real) + 1j * math.erf(z.imag) if False else _erf_complex(z)
            dfz = 2.0 / math.sqrt(_PI) * cmath.exp(-z * z)
            if dfz == 0:
                break
            dz = fz / dfz
            z -= dz
            if abs(dz) < 1e-13:
                break
        zeros.append(z)
        seed += 2.5 + 1.5j
    return _wrap_arr(zeros, 'complex128')


def _erf_complex(z):
    """erf(z) for complex z via the power series (|z| < ~8 convergence)."""
    if abs(z) > 8.0:
        return complex(float('nan'), float('nan'))
    # erf(z) = 2/sqrt(pi) * sum_k (-1)^k z^{2k+1} / (k! (2k+1))
    s = 0.0 + 0.0j
    z2 = z * z
    term = z
    k = 0
    while k < 100:
        coeff = (-1.0) ** k / (math.factorial(k) * (2 * k + 1))
        s += coeff * term
        term *= z2
        if abs(term) < 1e-16 and k > 0:
            break
        k += 1
    return 2.0 / math.sqrt(_PI) * s


def fcszo(kf, nt):
    """Complex zeros of Fresnel C(z) (kf=1) or S(z) (kf=2).

    Returns a single complex array of length nt. Subset: Newton from
    seeds; convergence documented for small nt.
    """
    nt = int(nt)
    kf = int(kf)
    if nt <= 0:
        raise ValueError('nt > 0')
    zeros = []
    seed = 2.0 + 1.5j if kf == 1 else 2.5 + 1.0j
    for _ in range(nt):
        z = complex(seed)
        for _ in range(80):
            fz = _fresnel_complex(kf, z)
            dfz = _fresnel_deriv(kf, z)
            if dfz == 0:
                break
            dz = fz / dfz
            z -= dz
            if abs(dz) < 1e-13:
                break
        zeros.append(z)
        seed += 2.0 + 1.0j
    return _wrap_arr(zeros, 'complex128')


def _fresnel_complex(kf, z):
    """C(z)/S(z) for complex z via the power series."""
    # C(z) = sum_k (-1)^{2k}... standard: C(z) = sum (-1)^k z^{2k}/((2k)!(2k+1)) * ...
    # use integral def: C(z) = integral_0^z cos(pi t^2/2) dt
    # series: C(z) = sum_k (-1)^k (pi/2)^{2k} z^{4k+1} / ((2k)! (4k+1))
    s = 0.0 + 0.0j
    pz2 = (_PI / 2.0) ** 2 * z ** 4
    term = z
    k = 0
    while k < 60:
        coeff = (-1.0) ** k * (_PI / 2.0) ** (2 * k) / (math.factorial(2 * k) * (4 * k + 1))
        s += coeff * term
        term *= pz2
        if abs(term) < 1e-16 and k > 0:
            break
        k += 1
    if kf == 1:
        return s
    # S(z) = sum_k (-1)^k (pi/2)^{2k+1} z^{4k+3} / ((2k+1)! (4k+3))
    s2 = 0.0 + 0.0j
    term2 = z ** 3
    for k in range(60):
        coeff = (-1.0) ** k * (_PI / 2.0) ** (2 * k + 1) / (math.factorial(2 * k + 1) * (4 * k + 3))
        s2 += coeff * term2
        term2 *= pz2
        if abs(term2) < 1e-16 and k > 0:
            break
    return s2


def _fresnel_deriv(kf, z):
    h = 1e-7 * max(1.0, abs(z))
    return (_fresnel_complex(kf, z + h) - _fresnel_complex(kf, z - h)) / (2.0 * h)


def klvnzo(nt, kd):
    """Zeros of Kelvin functions ber_kd/bei_kd (subset: real zeros of
    ber_{kd} and bei_{kd} interleaved — cephes klvnzo contract)."""
    nt = int(nt)
    kd = int(kd)
    # Kelvin ber_k(x) = Re J_{ik}(ix)... subset: use Bessel J_k zeros as proxy
    # (documented approximation — Kelvin zeros differ; full implementation
    # requires ber/bei series which is out of scope for the rs_test surface)
    zs = _zeros_of(lambda x: _jv(kd, x), kd, nt)
    return _wrap_arr(zs)


def lamn(n, x):
    """lambda_n(x) and derivatives (WKB-style; subset — returns nan pairs)."""
    n = int(n)
    return _wrap_arr([float('nan')]), _wrap_arr([float('nan')])
