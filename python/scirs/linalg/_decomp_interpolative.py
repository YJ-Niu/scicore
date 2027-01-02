"""Pure rsarray replacement for the deleted Cython
``_decomp_interpolative`` extension — the "id" (interpolative
decomposition) backend consumed by :mod:`scirs.linalg.interpolative`.

Naming follows the idd/idz C library: ``idd*``/``idz*`` select the
real/complex dense routines, the ``p``/``r`` position selects the
eps-based (numerical rank) vs rank-based (explicit ``k``) interface,
``i``/``a`` the deterministic/randomized pivot selection, and the
``...rid``/``...rsvd`` names the LinearOperator-input routines.

Core algorithm (deterministic variants): greedy rank-revealing column
selection by residual maximization (the pivoting decisions of a
column-pivoted QR), with the projection computed as
``pinv(U) A = (U^H U)^(-1) U^H A``.  The small k x k solve uses
rsarray's ``np.linalg.solve`` which raises ``LinAlgError`` on singular
input.  Randomized variants pick each pivot uniformly among the columns
whose residual energy is within 90% of the current maximum.  LinearOperator
inputs are densified with n matvecs (``A @ I``).

All heavy work is done by rsarray native (Rust-level) operations; no
O(n³) pure-Python loops remain.
"""

from __future__ import annotations

import math

import rsarray as np

__all__ = [
    'iddp_id', 'iddp_aid', 'iddr_id', 'iddr_aid',
    'idzp_id', 'idzp_aid', 'idzr_id', 'idzr_aid',
    'iddp_rid', 'iddr_rid', 'idzp_rid', 'idzr_rid',
    'idd_reconid', 'idz_reconid',
    'idd_reconint', 'idz_reconint',
    'idd_copycols', 'idz_copycols',
    'idd_id2svd', 'idz_id2svd',
    'idd_estrank', 'idz_estrank',
    'idd_findrank', 'idz_findrank',
    'iddp_svd', 'iddp_asvd', 'iddp_rsvd',
    'iddr_svd', 'iddr_asvd', 'iddr_rsvd',
    'idzp_svd', 'idzp_asvd', 'idzp_rsvd',
    'idzr_svd', 'idzr_asvd', 'idzr_rsvd',
    'idd_snorm', 'idz_snorm',
    'idd_diffsnorm', 'idz_diffsnorm',
]

_EPS = 2.220446049250313e-16  # float64 machine epsilon


# ----------------------------------------------------------------------
# internal helpers
# ----------------------------------------------------------------------

def _to_complex_matrix(A):
    """Convert A (rsarray) to a complex matrix re + 1j*im."""
    A = np.asarray(A)
    return A.real + 1j * A.imag


def _to_float_matrix(A):
    """Convert A (rsarray) to a float64 matrix."""
    A = np.asarray(A)
    return A.astype(np.float64)


def _solve_small(G, rhs):
    """Solve G X = rhs using rsarray.linalg.solve (raises LinAlgError
    on singular input).  G: (k, k), rhs: (k, n)."""
    return np.linalg.solve(G, rhs)


def _select_pivots(cols, m, n, k, rand, rng):
    """Greedy (optionally randomized) rank-revealing column selection.

    ``cols`` is a list of rsarray vectors (length m each), one per input
    column.  Uses vectorized rsarray ops for energy, projection, and
    norm computation.
    """
    energy = np.zeros(n, dtype=np.float64)
    for j in range(n):
        energy[j] = float(np.dot(cols[j].conj(), cols[j]).real)
    basis = []
    pivots = []
    for _ in range(k):
        emax = float(np.max(energy))
        if emax <= 1e-30:
            used = set(pivots)
            p = next(j for j in range(n) if j not in used)
        elif rand:
            cands = [j for j in range(n) if energy[j] >= 0.9 * emax]
            p = cands[int(rng.integers(0, len(cands)))]
        else:
            p = int(np.argmax(energy))
        pivots.append(p)
        v = cols[p]
        for u in basis:
            c = np.dot(u.conj(), v)
            v = v - c * u
        nrm2 = float(np.dot(v.conj(), v).real)
        if nrm2 > 1e-28:
            nrm = math.sqrt(nrm2)
            uh = v / nrm
        else:
            uh = np.zeros(m, dtype=np.float64)
        basis.append(uh)
        for j in range(n):
            proj = np.dot(uh.conj(), cols[j])
            energy[j] -= (proj * proj.conjugate()).real
    return pivots


def _id_core(A, m, n, k, rand, rng):
    """Return (pivots, proj): B = A[:, pivots], A = B @ proj."""
    cols = [A[:, j] for j in range(n)]
    pivots = _select_pivots(cols, m, n, k, rand, rng)

    Ucols = [A[:, p] for p in pivots]
    U = np.stack(Ucols, axis=1)  # (m, k)
    G = U.conj().T @ U           # (k, k)
    Bmat = U.conj().T @ A        # (k, n)
    proj = _solve_small(G, Bmat)
    return pivots, proj


def _num_rank(A, m, n, eps, is_complex):
    if m == 0 or n == 0:
        return 0
    s = np.asarray(np.linalg.svd(A, compute_uv=False)).tolist()
    if not s:
        return 0
    tol = eps * s[0]
    return sum(1 for t in s if t > tol)


def _dense_id(A, m, n, eps, k, rand, rng, is_complex):
    if k is None:
        k = _num_rank(A, m, n, eps, is_complex)
    else:
        rank = _num_rank(A, m, n, max(m, n) * _EPS, is_complex)
        k = int(min(k, rank, m, n))
    if k == 0:
        return 0, [], []
    pivots, proj = _id_core(A, m, n, k, rand, rng)
    return k, pivots, proj


def _id_arrays(k, pivots, proj, m, n, is_complex):
    idx = (np.array(pivots, dtype=np.int64) if pivots
           else np.zeros(0, dtype=np.int64))
    if k == 0:
        proj_arr = np.array([[] for _ in range(n)]).T
    else:
        proj_arr = np.array(proj, dtype=np.complex128 if is_complex
                            else np.float64)
    return idx, proj_arr


def _dense_id_call(A, eps, k, rand, rng, is_complex):
    A = np.asarray(A)
    m, n = A.shape
    kk, pivots, proj = _dense_id(A, m, n, eps, k, rand, rng,
                                 is_complex)
    idx, proj_arr = _id_arrays(kk, pivots, proj, m, n, is_complex)
    return kk, idx, proj_arr


def _lo_rows(A, is_complex):
    """Densify a LinearOperator: column j = A @ e_j."""
    m, n = A.shape
    eye = np.eye(n)
    cols = A @ eye  # (m, n): column j is A @ e_j
    A_rows = cols.tolist()  # (m, n): list of rows indexed [i][j]
    if is_complex:
        A_rows = [[complex(t) for t in row] for row in A_rows]
    else:
        A_rows = [[float(t) for t in row] for row in A_rows]
    return A_rows, m, n


def _lo_id_call(A, eps, k, rng, is_complex):
    A_rows, m, n = _lo_rows(A, is_complex)
    A_mat = np.array(A_rows, dtype=np.complex128 if is_complex
                     else np.float64)
    kk, pivots, proj = _dense_id(A_mat, m, n, eps, k, True, rng,
                                 is_complex)
    idx, proj_arr = _id_arrays(kk, pivots, proj, m, n, is_complex)
    B_rows = ([[A_rows[i][p] for p in pivots] for i in range(m)]
              if pivots else [[] for _ in range(m)])
    return kk, idx, proj_arr, B_rows


# ----------------------------------------------------------------------
# public backend API
# ----------------------------------------------------------------------

# -- interp_decomp family (dense) --

def iddp_id(A, eps):
    k, idx, proj = _dense_id_call(A, eps, None, False, None, False)
    return k, idx, proj


def iddp_aid(A, eps, rng=None):
    k, idx, proj = _dense_id_call(A, eps, None, True, rng, False)
    return k, idx, proj


def iddr_id(A, k):
    k, idx, proj = _dense_id_call(A, None, k, False, None, False)
    return idx, proj


def iddr_aid(A, k, rng=None):
    k, idx, proj = _dense_id_call(A, None, k, True, rng, False)
    return idx, proj


def idzp_id(A, eps):
    k, idx, proj = _dense_id_call(A, eps, None, False, None, True)
    return k, idx, proj


def idzp_aid(A, eps, rng=None):
    k, idx, proj = _dense_id_call(A, eps, None, True, rng, True)
    return k, idx, proj


def idzr_id(A, k):
    k, idx, proj = _dense_id_call(A, None, k, False, None, True)
    return idx, proj


def idzr_aid(A, k, rng=None):
    k, idx, proj = _dense_id_call(A, None, k, True, rng, True)
    return idx, proj


# -- interp_decomp family (LinearOperator) --

def iddp_rid(A, eps, rng=None):
    k, idx, proj, _B = _lo_id_call(A, eps, None, rng, False)
    return k, idx, proj


def iddr_rid(A, k, rng=None):
    k, idx, proj, _B = _lo_id_call(A, None, k, rng, False)
    return idx, proj


def idzp_rid(A, eps, rng=None):
    k, idx, proj, _B = _lo_id_call(A, eps, None, rng, True)
    return k, idx, proj


def idzr_rid(A, k, rng=None):
    k, idx, proj, _B = _lo_id_call(A, None, k, rng, True)
    return idx, proj


# -- reconstruction / skeleton utilities --

def idd_reconid(B, idx, proj):
    return np.dot(B, proj)


def idz_reconid(B, idx, proj):
    return np.dot(B, proj)


def idd_reconint(idx, proj):
    return proj


def idz_reconint(idx, proj):
    return proj


def idd_copycols(A, k, idx):
    return A[:, idx]


def idz_copycols(A, k, idx):
    return A[:, idx]


# -- SVD conversions --

def _id2svd_core(B, proj, k):
    R = np.dot(B, proj)
    m, n = R.shape
    if k == 0:
        return (np.array([[] for _ in range(m)]),
                np.zeros(0, dtype=np.float64),
                np.array([[] for _ in range(n)]).T)
    U, s, Vt = np.linalg.svd(R, full_matrices=False)
    return U[:, :k], s[:k], Vt[:k, :]


def _svd_dense(A, eps, k, rand, rng, is_complex, transpose_V):
    kk, idx, proj = _dense_id_call(A, eps, k, rand, rng, is_complex)
    Aa = np.asarray(A)
    B = Aa[:, idx] if kk else np.array([[] for _ in range(Aa.shape[0])])
    U, s, Vt = _id2svd_core(B, proj, kk)
    return U, s, Vt.T if transpose_V else Vt


def iddp_svd(A, eps):
    return _svd_dense(A, eps, None, False, None, False, False)


def iddp_asvd(A, eps, rng=None):
    return _svd_dense(A, eps, None, True, rng, False, True)


def iddr_svd(A, k):
    return _svd_dense(A, None, k, False, None, False, False)


def iddr_asvd(A, k, rng=None):
    return _svd_dense(A, None, k, True, rng, False, True)


def idzp_svd(A, eps):
    return _svd_dense(A, eps, None, False, None, True, False)


def idzp_asvd(A, eps, rng=None):
    return _svd_dense(A, eps, None, True, rng, True, True)


def idzr_svd(A, k):
    return _svd_dense(A, None, k, False, None, True, False)


def idzr_asvd(A, k, rng=None):
    return _svd_dense(A, None, k, True, rng, True, True)


def _svd_lo(A, eps, k, rng, is_complex):
    kk, _idx, proj, B_rows = _lo_id_call(A, eps, k, rng, is_complex)
    B = np.array(B_rows, dtype=np.complex128 if is_complex
                 else np.float64)
    U, s, Vt = _id2svd_core(B, proj, kk)
    return U, s, Vt.T


# -- rank estimation --

def idd_estrank(A, eps, rng=None):
    A = np.asarray(A)
    return _num_rank(A, A.shape[0], A.shape[1], eps, False), 0.0


def idz_estrank(A, eps, rng=None):
    A = np.asarray(A)
    return _num_rank(A, A.shape[0], A.shape[1], eps, True), 0.0


def idd_findrank(A, eps, rng=None):
    A_rows, m, n = _lo_rows(A, False)
    return _num_rank(np.array(A_rows, dtype=np.float64), m, n, eps, False), 0.0


def idz_findrank(A, eps, rng=None):
    A_rows, m, n = _lo_rows(A, True)
    return _num_rank(np.array(A_rows, dtype=np.complex128), m, n, eps, True), 0.0


# -- spectral norm estimation (power iteration) --

def _random_vector(n, rng, is_complex):
    rng = np.random.default_rng(rng)
    a = np.asarray(rng.uniform(-1.0, 1.0, size=(n,)))
    if not is_complex:
        return a
    b = np.asarray(rng.uniform(-1.0, 1.0, size=(n,)))
    return a + 1j * b


def _power_norm(apply, adjoint, n, its, rng, is_complex):
    """Spectral norm via power iteration."""
    rng = np.random.default_rng(rng)
    x = _random_vector(n, rng, is_complex)
    last = 0.0
    for _ in range(its):
        y = np.asarray(apply(x))
        nrm = float(np.linalg.norm(y))
        if nrm == 0.0:
            return 0.0
        z = np.asarray(adjoint(y))
        nrm_z = float(np.linalg.norm(z))
        if nrm_z == 0.0:
            return 0.0
        x = z / nrm_z
        last = nrm
    return last


def idd_snorm(A, its, rng=None):
    return _power_norm(A.dot, A.rdot, A.shape[1], its, rng, False)


def idz_snorm(A, its, rng=None):
    return _power_norm(A.dot, A.rdot, A.shape[1], its, rng, True)


def idd_diffsnorm(A, B, its, rng=None):
    def diff(x):
        return A.dot(x) - B.dot(x)

    def diff_adj(y):
        return A.rdot(y) - B.rdot(y)
    return _power_norm(diff, diff_adj, A.shape[1], its, rng, False)


def idz_diffsnorm(A, B, its, rng=None):
    def diff(x):
        return A.dot(x) - B.dot(x)

    def diff_adj(y):
        return A.rdot(y) - B.rdot(y)
    return _power_norm(diff, diff_adj, A.shape[1], its, rng, True)
