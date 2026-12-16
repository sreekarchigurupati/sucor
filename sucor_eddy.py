"""Eddy-current and motion correction of a diffusion series, without a
reference scan.

Every volume is compared with a prediction of that same volume, made from all
the other volumes by a Gaussian process over the gradient directions and
b-values. The prediction has the contrast of the volume it predicts, so a
high-b volume is never registered to a b0. For each volume the code estimates
a rigid motion and a displacement field along the phase-encoding (PE) axis for
the eddy currents (linear in space by default, or quadratic), and corrects the
volume for the susceptibility field, the motion and the eddy field in one
resampling. Prediction and estimation are repeated a few times.

The rigid motion is found by least squares, together with a displacement along
PE that is linear in position. Without that displacement the fit would take
part of the eddy distortion for a rotation of the head.

The Gaussian process has no settings to choose: its parameters are fitted to
each dataset by maximising the marginal likelihood.

The susceptibility field comes from ``sucor.sucor``.
``eddy_correct_pair`` corrects the two series of an opposite-PE
acquisition, and ``eddy_correct_series`` one series given its field.
"""

import contextlib
import os
import sys
import threading

import numpy as np

import sucor as _S
from sucor_kernels import (
    gradient_normal_equations,
    joint_resample,
    pullback_field,
    rigid_eddy_normal_equations,
)

__all__ = [
    "eddy_correct_pair",
    "eddy_correct_series",
    "estimate_volume_eddy_field",
    "mean_b0_pair",
]


# ============================================================================
# Gaussian-process q-space predictor
# ============================================================================


def _angular_gram(bvecs):
    """Angle between every pair of gradient directions, ignoring their sign (g and -g
    count as the same direction).

    Returns theta[i, j] = arccos(|<g_i, g_j>|) in radians. Volumes without a direction
    (b0) have no meaningful angle; the caller relates them to other volumes by b-value
    alone."""
    g = np.asarray(bvecs, dtype=np.float64)
    if g.shape[0] == 3:
        g = g.T  # -> (N, 3)
    norm = np.linalg.norm(g, axis=1, keepdims=True)
    unit = g / np.where(norm > 1e-8, norm, 1.0)
    dots = np.clip(np.abs(unit @ unit.T), 0.0, 1.0)
    theta = np.arccos(dots)
    return theta, (norm[:, 0] > 1e-8)  # theta, is_directional


def _qspace_kernel(theta, bvals, is_dir, l_ang, l_b, mix):
    """How strongly the signals of two volumes are related (the covariance, for unit
    signal variance).

        k(i,j) = [(1-mix) + mix * exp(-sin(theta)^2 / (2 l_ang^2))]
                 * exp(-(b_i-b_j)^2 / (2 l_b^2))

    Because ``sin(theta)^2 = 1 - <g_i, g_j>^2 = 0.5 * ||g_i g_i^T - g_j g_j^T||_F^2``
    is a squared Euclidean distance on the antipodally symmetric embedding ``g -> g g^T``,
    the angular factor is unconditionally positive semi-definite for every ``l_ang > 0``
    while matching ``exp(-theta^2 / (2 l_ang^2))`` at small angles.

    ``mix`` sets the weight of the angular term, which applies only when both volumes
    have a direction; a b0 and a DWI share only the ``1 - mix`` term."""
    b = np.asarray(bvals, dtype=np.float64)
    db = (b[:, None] - b[None, :]) / max(l_b, 1e-6)
    bterm = np.exp(-0.5 * db * db)
    ang = np.exp(-0.5 * (np.sin(theta) / max(l_ang, 1e-6)) ** 2)
    dd = is_dir[:, None] & is_dir[None, :]
    ater = (1.0 - mix) + mix * np.where(dd, ang, ~is_dir[:, None] & ~is_dir[None, :])
    return ater * bterm


def _fit_gp_hyperparams(S_sub, theta, bvals, is_dir):
    """Fit (l_ang, l_b, mix, noise) by maximising the marginal likelihood.

    The kernel is the same for every voxel, so the likelihood of a sample of voxels
    depends only on K and on the matrix G = S_sub @ S_sub.T / n_vox. The signal variance
    has a closed form. Returns a dict of the fitted values."""
    from scipy.linalg import cho_solve
    from scipy.optimize import minimize

    N = S_sub.shape[0]
    nv = S_sub.shape[1]
    G = (S_sub @ S_sub.T) / nv  # (N, N) empirical covariance

    def nll(logp):
        l_ang, l_b, noise = np.exp(logp[0]), np.exp(logp[1]), np.exp(logp[2])
        mix = 1.0 / (1.0 + np.exp(-logp[3]))  # sigmoid -> (0,1)
        K = _qspace_kernel(theta, bvals, is_dir, l_ang, l_b, mix)
        K = K + noise * np.eye(N)
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return 1e12
        # profile signal variance s2 = tr(K^{-1} G) / N ; NLL up to const:
        #   N/2 logdet K + nv*N/2 log(s2) + const
        s2 = np.trace(cho_solve((L, True), G)) / N
        if not np.isfinite(s2) or s2 <= 0:
            return 1e12
        logdet = 2.0 * np.log(np.diag(L)).sum()
        return 0.5 * logdet + 0.5 * N * np.log(s2)

    # starting point: angular scale 0.5 rad, b-value scale from the spread of the
    # b-values, small noise
    b_spread = max(np.std(bvals), 1.0)
    x0 = np.array([np.log(0.5), np.log(b_spread), np.log(0.05), 0.0])
    bounds = [
        (np.log(0.1), np.log(2.0)),
        (np.log(b_spread * 0.2), np.log(b_spread * 5)),
        (np.log(1e-3), np.log(1.0)),
        (-4.0, 4.0),
    ]
    res = minimize(nll, x0, method="L-BFGS-B", bounds=bounds)
    p = res.x
    return {
        "l_ang": float(np.exp(p[0])),
        "l_b": float(np.exp(p[1])),
        "noise": float(np.exp(p[2])),
        "mix": float(1.0 / (1.0 + np.exp(-p[3]))),
    }


def _masked_signal(signal, midx):
    """The masked voxels of an (X, Y, Z, N) series in float64, as (N, n_vox). The memory
    layout is that of ``np.asarray(signal, float64)[mask].T`` (the last digits of the
    results below depend on it), but the 4-D float64 copy is never made."""
    N = signal.shape[-1]
    return (
        np.ascontiguousarray(signal)
        .reshape(-1, N)[midx]
        .astype(np.float64, copy=False)
        .T
    )


def _gp_leave_one_out(S, bvals, bvecs, *, max_fit_voxels=4000, rng_seed=0):
    """Predict every DWI volume from all the other volumes (leave-one-out Gaussian
    process).

    ``S`` is the masked signal (N, n_vox); it is overwritten. The kernel parameters are
    fitted on a random sample of at most ``max_fit_voxels`` voxels. Returns
    ``(loo, hyper)``, with ``loo`` of shape (N, n_vox).

    The covariance K is the same for every voxel, so it is factored once and the
    predictions of all volumes come from one solve and one matrix product (Rasmussen &
    Williams, eq. 5.12):

        alpha = Kinv @ (S - mu)
        loo = mu + (S - mu) - alpha / diag(Kinv)
    """
    N = S.shape[0]
    mu = S.mean(axis=0, keepdims=True)  # per-voxel mean over volumes
    Sc = np.subtract(S, mu, out=S)  # centred
    del S

    theta, is_dir = _angular_gram(bvecs)
    nv = Sc.shape[1]
    rng = np.random.default_rng(rng_seed)
    idx = rng.choice(nv, size=min(max_fit_voxels, nv), replace=False)
    hyper = _fit_gp_hyperparams(Sc[:, idx], theta, bvals, is_dir)

    from scipy.linalg import cho_solve

    K = _qspace_kernel(theta, bvals, is_dir, hyper["l_ang"], hyper["l_b"], hyper["mix"])
    K = K + hyper["noise"] * np.eye(N)
    L = np.linalg.cholesky(K)
    Kinv = cho_solve((L, True), np.eye(N))
    diag = np.diag(Kinv)[:, None]  # (N, 1)
    loo = Kinv @ Sc  # alpha, (N, n_vox)
    loo /= diag
    np.subtract(Sc, loo, out=loo)  # LOO residual prediction (centred)
    Sc *= Kinv.sum(axis=1, keepdims=True) / (diag * max(N - 1, 1))
    loo -= Sc  # take predicted volume out of the mean
    del Sc
    loo += mu  # add the per-voxel mean back
    return loo, hyper


def _bvec_rotation(A_vox, affine):
    """Rotation taking a raw volume's b-vector to the corrected volume's frame."""
    from scipy.linalg import polar

    lin = np.asarray(affine, dtype=np.float64)[:3, :3]
    size = np.linalg.norm(lin, axis=0)
    R, _ = polar(np.asarray(A_vox)[:3, :3] * size[:, None] / size[None, :])
    if np.linalg.det(R) < 0:  # guard against reflection
        R[:, 0] *= -1.0
    if np.linalg.det(lin) > 0:
        flip = np.array([-1.0, 1.0, 1.0])
        R = R * flip[:, None] * flip[None, :]
    return R.T


# ============================================================================
# Per-volume eddy PE-displacement field (aligns one volume to its prediction)
# ============================================================================


def _decompose_affine(aff, pe_axis):
    """Split a 4x4 voxel-space transform into a rigid part (rotation and translation,
    used for the motion and to rotate the b-vectors) and one number for the eddy
    currents (the stretch along PE).

    The 3x3 part is factored as R @ S, with R a rotation and S a symmetric stretch
    (polar decomposition). The rigid part keeps R and the translation; the eddy number
    is S[pe, pe] - 1."""
    from scipy.linalg import polar

    A = np.asarray(aff, dtype=np.float64)
    R, S = polar(A[:3, :3])  # lin = R @ S
    if np.linalg.det(R) < 0:  # guard against reflection
        R[:, 0] *= -1.0
        S[0, :] *= -1.0
    rigid = np.eye(4)
    rigid[:3, :3] = R
    rigid[:3, 3] = A[:3, 3]
    eddy_lin = float(S[pe_axis, pe_axis] - 1.0)
    return rigid, eddy_lin


def _accelerate_blas_setter():
    """Apple Accelerate's BLASSetThreading (macOS 15+), or None elsewhere."""
    if sys.platform != "darwin":
        return None
    import ctypes
    import ctypes.util

    try:
        fn = ctypes.CDLL(ctypes.util.find_library("Accelerate")).BLASSetThreading
    except (OSError, AttributeError, TypeError):
        return None
    fn.argtypes, fn.restype = [ctypes.c_int], ctypes.c_int
    return fn


def worker_process_context():
    """How the per-volume worker processes are started.

    Forked where that is safe (nothing is imported again, and arrays are shared without
    copying), spawned otherwise. On macOS, some matrix products of Apple's Accelerate
    library run through Grand Central Dispatch; once the parent has made one, the same
    call crashes in a forked child. Forked workers are safe only if they can switch
    Accelerate to one thread (``worker_blas_single_thread``), which needs macOS 15."""
    import multiprocessing as mp

    try:
        fork = mp.get_context("fork")
    except ValueError:
        return mp.get_context()
    if sys.platform == "darwin" and _accelerate_blas_setter() is None:
        return mp.get_context("spawn")
    return fork


def worker_blas_single_thread():
    """Limit BLAS to one thread inside a pool worker (each worker has its own volume, so
    more threads would only compete). The environment variables cover OpenBLAS, MKL and
    OpenMP libraries loaded later. Accelerate is switched directly, which also keeps
    forked workers on macOS safe (see ``worker_process_context``). Call it only in
    workers: in the parent it would slow the caller's own BLAS."""
    for _v in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[_v] = "1"
    setter = _accelerate_blas_setter()
    if setter is not None:
        setter(1)  # BLAS_THREADING_SINGLE_THREADED
    _S.configure_threads(1)  # and so do SUCOR's own threads


def _edges_from_centers(field_centers, n):
    """(N, n) centre field -> (N, n+1) edge field (SUCOR's convention)."""
    fr = field_centers.reshape(-1, n)
    ue = np.empty((fr.shape[0], n + 1))
    ue[:, 1:-1] = 0.5 * (fr[:, :-1] + fr[:, 1:])
    ue[:, 0] = fr[:, 0]
    ue[:, -1] = fr[:, -1]
    return ue


# Arrays that depend only on the grid (voxel coordinates, polynomial basis). They are
# built once and reused for every volume, one entry per kind: {kind: (key, array)}.
# ``eddy_correct_series`` fills this before it starts its worker processes, which then
# share the arrays, and empties it at the end.
_CACHE = {}
_CACHE_LOCK = threading.Lock()


def _cached_array(kind, key, build):
    """The array of ``kind`` for ``key`` from ``_CACHE``; ``build()`` makes it when the
    stored one is for another key."""
    with _CACHE_LOCK:
        hit = _CACHE.get(kind)
        if hit is not None and hit[0] == key:
            return hit[1]
    arr = build()
    with _CACHE_LOCK:
        _CACHE[kind] = (key, arr)
    return arr


def _poly_basis(sh, order):
    """Polynomial basis (Nvox, k) of a PE-last volume shape."""

    def build():
        cn = [((np.arange(s) - s / 2.0) / (s / 2.0)) for s in sh]
        grids = np.meshgrid(*cn, indexing="ij")
        cols = [np.ones(int(np.prod(sh)))] + [g.ravel() for g in grids]
        if order == "quadratic":
            d = len(sh)
            cols += [
                (grids[i] * grids[j]).ravel() for i in range(d) for j in range(i, d)
            ]
        return np.stack(cols, axis=1)  # (Nvox, k)

    return _cached_array("basis", (tuple(sh), order), build)


def _poly_basis_edges(sh, order):
    """The basis at the cell edges of every PE line, as rows ((lines * (n + 1)), k)."""

    def build():
        B = _poly_basis(sh, order)
        n, k = sh[-1], B.shape[1]
        basis_lines = B.reshape(-1, n, k)
        basis_edges = np.empty((basis_lines.shape[0], n + 1, k))
        basis_edges[:, 1:-1] = 0.5 * (basis_lines[:, :-1] + basis_lines[:, 1:])
        basis_edges[:, 0] = basis_lines[:, 0]
        basis_edges[:, -1] = basis_lines[:, -1]
        return basis_edges.reshape(-1, k)

    return _cached_array("basis_edges", (tuple(sh), order), build)


def _pullback(cdf, u_centers, *, rows=None):
    """PE lines resampled through the center field ``u_centers`` (all lines), given
    the lines' CDF (``sucor._cdf_batch``). ``rows``: the lines to resample, default
    all. As ``sucor._pullback_batch``, without a search: the voxel edges are at
    j - 0.5, so the edge to the left of a moved edge is found by rounding."""
    n = u_centers.shape[1]
    out = np.empty((cdf.shape[0] if rows is None else rows.size, n))
    pullback_field(cdf, u_centers, rows, out)
    return out


def _least_squares(A, b):
    """Least-squares solution of A x = b (minimum norm if A is rank deficient)."""
    return np.linalg.lstsq(A, b, rcond=None)[0]


def _register_low_order_field(a, p, n, edges, order, mask_last, *, n_gn=3, cdf=None):
    """Estimate a low-order eddy field along PE by registration: find the few polynomial
    coefficients for which the resampled acquired volume is closest to the prediction. A
    large displacement makes the fit worse, so the field stays bounded, unlike
    transport, which turns differences in contrast and noise into large displacements.

    Solved by Gauss-Newton steps. The eddy field is small, so pullback(acq, e+u) ~=
    warped - du . d(warped)/dPE, and each step is a weighted least-squares solve in
    closed form. This takes about ``n_gn`` resamplings where a general-purpose solver
    needs about 40, and it is the step that decides the speed.

    ``cdf``: ``sucor._cdf_batch`` of the acquired lines, if the caller has it. Only the
    PE lines that hold a masked voxel are resampled during the fit, the basis is cached
    per shape, and the quadratic derivative is formed on the masked voxels only."""
    sh = a.shape  # (*other, n), PE last
    B = _poly_basis(sh, order)  # (Nvox, k)
    k = B.shape[1]
    a_lines = a.reshape(-1, n)
    midx = np.flatnonzero(mask_last.reshape(-1))
    if midx.size < k + 1:  # too little brain signal
        return np.zeros(sh)
    if cdf is None:
        cdf = _S._cdf_batch(a_lines)
    n_lines = a_lines.shape[0]
    line = midx // n  # PE line of every masked voxel
    rows = np.flatnonzero(mask_last.reshape(-1, n).any(axis=1))
    if rows.size < 0.9 * n_lines:
        # fit on the lines that hold a masked voxel: positions of the masked voxels
        # there
        new_row = np.empty(n_lines, dtype=np.intp)
        new_row[rows] = np.arange(rows.size)
        m_sub = midx + (new_row[line] - line) * n
    else:
        rows, m_sub = None, midx
    p_m = p.reshape(-1)[midx]
    edge_row = edges[None, :]

    def pull(u_c):
        """Pullback of the fitted lines through the centre field u_c (all lines)."""
        return _pullback(cdf, u_c, rows=rows)

    coef = np.zeros(k)
    if order == "quadratic":
        # This fit resamples each line by its mapped voxel edges, so its derivative
        # includes the change in voxel width, which the linear fit below leaves out.
        BE = _poly_basis_edges(sh, order)
        e_lo = midx + line  # row of BE: left edge of each masked voxel
        be_lo = BE[e_lo]
        be_hi = BE[e_lo + 1]
        a_flat = a_lines.reshape(-1)
        line_n = line * n
        displacement = updated = None  # those of the accepted coefficients
        for _ in range(n_gn):
            if displacement is None:
                displacement = (B @ coef).reshape(-1, n)
                updated = pull(displacement)
            pos_flat = (edge_row + _edges_from_centers(displacement, n)).reshape(-1)
            rhs_m = p_m - updated.reshape(-1)[m_sub]
            old_error = np.mean(rhs_m**2)
            cols = []
            for e in (e_lo, e_lo + 1):  # acquired sample at the mapped edge
                pos = pos_flat[e]
                s = a_flat[line_n + np.clip(np.floor(pos + 0.5).astype(int), 0, n - 1)]
                s[(pos <= edges[0]) | (pos >= edges[-1])] = 0.0
                cols.append(s)
            J = cols[1][:, None] * be_hi - cols[0][:, None] * be_lo
            dcoef = _least_squares(J, rhs_m)
            if not np.all(np.isfinite(dcoef)):
                break
            for step in (1.0, 0.5, 0.25, 0.125):
                candidate = coef + step * dcoef
                cand_disp = (B @ candidate).reshape(-1, n)
                if np.min(1 + np.diff(cand_disp, axis=1)) <= 0.05:
                    continue
                cand_upd = pull(cand_disp)
                if np.mean((p_m - cand_upd.reshape(-1)[m_sub]) ** 2) < old_error:
                    coef, displacement, updated = candidate, cand_disp, cand_upd
                    break
            else:
                break
        return (
            (B @ coef).reshape(sh) if displacement is None else displacement.reshape(sh)
        )
    Bm = B[midx]
    normal, rhs = np.empty((k, k)), np.empty(k)
    for _ in range(n_gn):
        warped = pull((B @ coef).reshape(-1, n))
        # The linear fit approximates the derivative by the image gradient. Its
        # least-squares step is solved from the normal equations (k by k).
        gradient_normal_equations(warped, m_sub, Bm, p_m, normal, rhs)
        dcoef = _least_squares(normal, rhs)
        if not np.all(np.isfinite(dcoef)):
            break
        coef = coef + dcoef
    return (B @ coef).reshape(sh)


def _fit_volume_eddy_field(acq, pred, pe_axis, *, field_model="linear"):
    """Fit the low-order PE eddy field bringing ``acq`` onto ``pred`` (no final resample).

    Returns ``(field, cdf, pe_last_shape)`` where ``field`` has the PE axis last.
    """
    if field_model not in ("linear", "quadratic"):
        raise ValueError(
            f'field_model must be "linear" or "quadratic", not {field_model!r}'
        )
    a = np.clip(
        np.ascontiguousarray(np.moveaxis(np.asarray(acq, float), pe_axis, -1)),
        0.0,
        None,
    )
    p = np.clip(
        np.ascontiguousarray(np.moveaxis(np.asarray(pred, float), pe_axis, -1)),
        0.0,
        None,
    )
    n = a.shape[-1]
    edges = np.arange(n + 1, dtype=np.float64) - 0.5
    cdf = _S._cdf_batch(a.reshape(-1, n))
    field = _register_low_order_field(
        a, p, n, edges, field_model, p > 0.05 * p.max(), cdf=cdf
    )
    return field, cdf, a.shape


def estimate_volume_eddy_field(acq, pred, pe_axis, *, field_model="linear"):
    """Estimate the eddy field along PE that brings a volume onto its prediction.

    The field is low-order in space and is fitted by registration. Transport
    between the volume and its prediction failed on real data (fields of about
    48 voxels), because the two differ in contrast and noise.

    Parameters
    ----------
    acq : ndarray, shape (X, Y, Z)
        Acquired volume.
    pred : ndarray, shape (X, Y, Z)
        Prediction of that volume, on the same grid.
    pe_axis : int
        Phase-encoding axis of the voxel array.
    field_model : {'linear', 'quadratic'}, optional
        Form of the eddy field in space.

    Returns
    -------
    corrected : ndarray, shape (X, Y, Z)
        ``acq`` resampled through the field, in the dtype of ``acq``.
    field : ndarray
        Displacement along PE in voxels, with the PE axis last.
    """
    pe_axis = _S._check_pe_axis(pe_axis)
    field, cdf, a_shape = _fit_volume_eddy_field(
        acq, pred, pe_axis, field_model=field_model
    )
    n = a_shape[-1]
    c_lines = _pullback(cdf, field.reshape(-1, n))
    corrected = np.moveaxis(c_lines.reshape(a_shape), -1, pe_axis)
    out_dtype = np.asarray(acq).dtype
    if np.issubdtype(out_dtype, np.integer):
        lim = np.iinfo(out_dtype)
        corrected = np.clip(np.rint(corrected), lim.min, lim.max)
    return corrected.astype(out_dtype, copy=False), field


# ============================================================================
# Outer loop: GP-predict -> per-volume rigid + eddy field -> resample -> iterate
# ============================================================================

_VOL_CTX = {}

# Large arrays of a series, shared with the pool that ``eddy_correct_series``
# keeps for all iterations. With worker processes the arrays are in shared
# memory (``_SharedBlocks``), so no volume is copied between processes. Keys:
# series, corrected (X, Y, Z, N); pred, sc0_d (N, ...), volume first so that a
# worker reads its volume from one block of memory.
_POOL = {}
# Forked workers inherit ``_POOL``, so one multi-process call fills it at a time.
_POOL_LOCK = threading.Lock()

# The shared-memory blocks a spawned worker has attached to, kept open for as
# long as the worker uses the arrays in ``_POOL``.
_ATTACHED = []


class _SharedBlocks:
    """Shared-memory blocks holding arrays that the parent and its worker
    processes read and write.

    With ``named=False`` the blocks are anonymous shared mappings, which forked
    workers inherit. They are not files in ``/dev/shm``, which a container
    limits to 64 MB by default: larger named blocks end the workers there with
    a bus error. With ``named=True`` the blocks have names
    (``multiprocessing.shared_memory``) that spawned workers, which is what
    Windows and older macOS use, attach to (``attach``)."""

    def __init__(self, *, named=True):
        self._blocks = {}
        self._named = named

    def new(self, key, shape, dtype):
        """A zero-filled array of ``shape`` and ``dtype`` in a new block."""
        dtype = np.dtype(dtype)
        nbytes = int(np.prod(shape)) * dtype.itemsize
        if not self._named:
            import mmap

            shm = mmap.mmap(-1, max(nbytes, 1))  # shared, anonymous, zero-filled
            self._blocks[key] = (shm, tuple(shape), dtype.str)
            return np.ndarray(shape, dtype=dtype, buffer=shm)
        from multiprocessing import shared_memory

        shm = shared_memory.SharedMemory(create=True, size=max(nbytes, 1))
        self._blocks[key] = (shm, tuple(shape), dtype.str)
        arr = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
        arr.fill(0)
        return arr

    def spec(self):
        """What a worker needs to attach: ``{key: (name, shape, dtype)}``."""
        return {
            key: (shm.name, shape, dtype)
            for key, (shm, shape, dtype) in self._blocks.items()
        }

    def __bool__(self):
        return bool(self._blocks)

    def release(self):
        """Free the blocks. Arrays that still point into one keep it mapped
        until they are gone, but its name is removed now."""
        for shm, _, _ in self._blocks.values():
            with contextlib.suppress(BufferError):
                shm.close()
            if self._named:
                with contextlib.suppress(FileNotFoundError):
                    shm.unlink()
        self._blocks = {}

    @staticmethod
    def attach(spec):
        """The arrays of ``spec`` (``_SharedBlocks.spec``), in a worker."""
        from multiprocessing import shared_memory

        arrays = {}
        for key, (name, shape, dtype) in spec.items():
            try:
                # the parent owns the block: do not track it here (Python 3.13)
                shm = shared_memory.SharedMemory(name=name, track=False)
            except TypeError:
                from multiprocessing import resource_tracker

                shm = shared_memory.SharedMemory(name=name)
                with contextlib.suppress(Exception):
                    resource_tracker.unregister(shm._name, "shared_memory")
            _ATTACHED.append(shm)
            arrays[key] = np.ndarray(shape, dtype=np.dtype(dtype), buffer=shm.buf)
        return arrays


def _set_context(ctx):
    """Store the read-only context of a series for ``_correct_volume``."""
    _VOL_CTX.pop("_fields", None)
    _VOL_CTX.update(ctx)


def _volume_worker_init(ctx, spec):
    """Set up a pool worker: one BLAS thread (the workers already use every core, one
    volume each), then the context. ``spec``: the shared arrays a spawned worker
    attaches to; None in a forked worker, which has inherited them in ``_POOL``."""
    worker_blas_single_thread()
    with contextlib.suppress(Exception):
        import threadpoolctl

        _VOL_CTX["_tpl"] = threadpoolctl.threadpool_limits(1)
    _set_context(ctx)
    if spec is not None:
        _POOL.clear()
        _POOL.update(sc0_d=None)
        _POOL.update(_SharedBlocks.attach(spec))


def _context_fields(c):
    """(susceptibility field, its PE gradient) of a worker context, both C-contiguous
    float64; computed once per context (the gradient is a central difference along
    PE)."""
    f = c.get("_fields")
    if f is None:
        susc = np.ascontiguousarray(c["susc_field"], dtype=np.float64)
        f = c["_fields"] = (
            susc,
            np.ascontiguousarray(np.gradient(susc, axis=c["pe_axis"])),
        )
    return f


def _joint_resample(raw_vol, susc, susc_grad, A, pe_axis, eddy=None, eddy_grad=None):
    """Correct a raw volume for eddy, motion, and susceptibility in one trilinear
    interpolation.

    Each voxel x of the output grid is moved along PE by ``eddy`` (if given) to x',
    then by the motion ``A`` (voxel space) to x1, then along PE by the susceptibility
    field at x1. The raw volume is sampled there and multiplied by
    ``|1 + d(susc)/d(pe)|`` at x1 (and ``|1 + d(eddy)/d(pe)|`` at x if ``eddy_grad``
    is given); samples outside the volume take its edge values. ``A`` None means no
    motion; when ``eddy`` is also None, the field and its gradient are used as
    stored, without interpolating them. All array arguments: C-contiguous float64."""
    raw_vol = np.ascontiguousarray(raw_vol, dtype=np.float64)
    out = np.empty(raw_vol.shape)
    if A is not None:
        A = np.ascontiguousarray(A, dtype=np.float64)
    if eddy is not None:
        eddy = np.ascontiguousarray(eddy, dtype=np.float64)
    if eddy_grad is not None:
        eddy_grad = np.ascontiguousarray(eddy_grad, dtype=np.float64)
    joint_resample(raw_vol, susc, susc_grad, A, pe_axis, out, eddy, eddy_grad)
    return out


_RIGID_DS = 2  # rigid motion is estimated on volumes downsampled by this factor


def _downsample(vol):
    """``vol`` on a grid ``_RIGID_DS`` times coarser (linear interpolation)."""
    from scipy.ndimage import zoom

    return zoom(vol, 1.0 / _RIGID_DS, order=1)


def _downsampled_shape(shape):
    """Shape of ``_downsample`` of a volume of ``shape``."""
    return tuple(int(round(s * (1.0 / _RIGID_DS))) for s in shape)


def _downsampled_affine(affine, shape):
    """Voxel-to-world affine of ``_downsample`` of a volume of ``shape``."""
    coarse = np.array(_downsampled_shape(shape), dtype=np.float64)
    ratio = (np.array(shape, dtype=np.float64) - 1) / np.maximum(coarse - 1, 1)
    out = np.array(affine, dtype=np.float64)
    out[:3, :3] = out[:3, :3] * ratio
    return out


# (Gaussian sigma in voxels, subsampling) of each level of the rigid registration
_RIGID_LEVELS = ((1.5, 2), (0.0, 1))


def _rigid_about(rotvec, shift, center):
    """World affine of a rotation about ``center`` followed by a translation."""
    from scipy.spatial.transform import Rotation

    A = np.eye(4)
    A[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    A[:3, 3] = center - A[:3, :3] @ center + shift
    return A


def _fit_volume_motion(moving, static, affine, pe_axis, *, max_iter=20, tol=1e-3):
    """Rigid head motion that brings ``moving`` onto ``static``, by Gauss-Newton on the sum
    of squared differences. A displacement along PE that is linear in position and
    an intensity scale are fitted jointly with it and discarded
    (``rigid_eddy_normal_equations``), so eddy shear is not mistaken for head
    rotation. Without the scale, a volume that is brighter or darker than its
    prediction, such as the only b0 of a series, is misplaced.

    Both volumes are on the grid of ``affine``. Returns the world affine A with
    ``moving(A x) ~ static(x)``. The fit uses the voxels where ``static``
    is above 5% of its maximum, and stops when a step moves no point of a 60 mm
    sphere by more than about ``tol`` mm.
    """
    from scipy.ndimage import gaussian_filter

    moving = np.ascontiguousarray(moving, dtype=np.float64)
    static = np.ascontiguousarray(static, dtype=np.float64)
    affine = np.ascontiguousarray(affine, dtype=np.float64)
    inverse = np.ascontiguousarray(np.linalg.inv(affine))
    center = affine[:3, :3] @ ((np.array(static.shape) - 1) / 2.0) + affine[:3, 3]
    pe = affine[:3, pe_axis] / np.linalg.norm(affine[:3, pe_axis])
    A = np.eye(4)
    shear = np.zeros(3)
    normal = np.empty((9, 9))
    rhs = np.empty(9)
    for sigma, step in _RIGID_LEVELS:
        mov = gaussian_filter(moving, sigma) if sigma > 0 else moving
        sta = gaussian_filter(static, sigma) if sigma > 0 else static
        threshold = 0.05 * sta[::step, ::step, ::step].max()
        grad = np.ascontiguousarray(np.gradient(mov))
        for _ in range(max_iter):
            rigid_eddy_normal_equations(
                mov, grad, sta, step, threshold, affine, inverse, A, shear, pe,
                center, normal, rhs,
            )  # fmt: skip
            normal[np.diag_indices(9)] *= 1.0 + 1e-6
            d = np.linalg.solve(normal, rhs)
            A = _rigid_about(d[:3], d[3:6], center) @ A
            shear += d[6:]
            moved = np.linalg.norm(d[:3]) + np.linalg.norm(d[6:])
            if moved * 60.0 + np.linalg.norm(d[3:6]) < tol:
                break
    return A


def _correct_volume_susceptibility_only(v, *, sh=_POOL, ctx=_VOL_CTX):
    """Correct raw volume v for susceptibility only (with optional prealign). The
    result does not change between iterations, so it is computed once: it is the first
    ``corrected`` volume, and its downsampled copy is the image that the rigid
    registration moves in every iteration."""
    susc, grad = _context_fields(ctx)
    raw_v = sh["series"][..., v].astype(np.float64)
    s0 = _joint_resample(raw_v, susc, grad, ctx.get("prealign"), ctx["pe_axis"])
    sh["corrected"][..., v] = s0  # cast to float32 on assignment
    if sh["sc0_d"] is not None:
        sh["sc0_d"][v] = _downsample(s0)
    return v


def _correct_volume(c, raw_v, pred_v, sc0_d, b0=False):
    """Rigid motion + eddy PE field of one volume against its GP prediction.
    ``sc0_d``: the downsampled susceptibility-only volume, or None to compute it.
    ``b0``: if True, the volume has no diffusion gradient and gets no eddy field.
    Returns (corrected volume (float64), rotation, mean |eddy field|)."""
    pe, affine, prealign = c["pe_axis"], c["affine"], c.get("prealign")
    susc, grad = _context_fields(c)
    raw_v = np.asarray(raw_v, dtype=np.float64)
    pred_v = np.asarray(pred_v, dtype=np.float64)
    # a lone b0 has no volume of its contrast to be registered to
    if c["correct_motion"] and not (b0 and c.get("n_b0", 0) == 1):
        if sc0_d is None:
            sc0_d = _downsample(_joint_resample(raw_v, susc, grad, prealign, pe))
        # The head motion is one rigid transform in world space, so it is estimated on
        # volumes downsampled by ``_RIGID_DS`` (about 8 times fewer voxels) and applied
        # at full resolution.
        aff_d = _downsampled_affine(affine, raw_v.shape)
        try:
            A_world = _fit_volume_motion(sc0_d, _downsample(pred_v), aff_d, pe)
            A_vox = np.linalg.inv(affine) @ A_world @ affine  # world->full-res voxel
        except np.linalg.LinAlgError:  # nothing to fit, such as an empty prediction
            A_vox = np.eye(4)
        if prealign is not None:
            A_vox = prealign @ A_vox
    else:
        A_vox = prealign  # None: identity
    R = np.eye(3) if A_vox is None else _bvec_rotation(A_vox, affine)
    if b0:  # no diffusion gradient, no eddy field
        return _joint_resample(raw_v, susc, grad, A_vox, pe), R, 0.0
    sc = _joint_resample(raw_v, susc, grad, A_vox, pe)  # rigid+susceptibility for eddy fit
    eddy_field, _, _ = _fit_volume_eddy_field(
        sc, pred_v, pe, field_model=c["field_model"]
    )
    eddy_vol = np.ascontiguousarray(np.moveaxis(eddy_field, -1, pe))
    eddy_grad = np.ascontiguousarray(np.gradient(eddy_vol, axis=pe, edge_order=2))
    corrected_v = _joint_resample(
        raw_v, susc, grad, A_vox, pe, eddy=eddy_vol, eddy_grad=eddy_grad
    )
    return corrected_v, R, float(np.abs(eddy_field).mean())


def _correct_volume_in_worker(v, *, sh=_POOL, ctx=_VOL_CTX):
    """Correct volume ``v`` for ``eddy_correct_series`` (``_correct_volume``)."""
    sc0_d = None if sh["sc0_d"] is None else sh["sc0_d"][v]
    corrected_v, R, mean_u = _correct_volume(
        ctx, sh["series"][..., v], sh["pred"][v], sc0_d, bool(ctx["is_b0"][v])
    )
    sh["corrected"][..., v] = corrected_v  # cast to float32 on assignment
    return v, R, mean_u


def eddy_correct_series(
    series,
    bvals,
    bvecs,
    susc_field,
    pe_axis,
    voxel_sizes=None,
    affine=None,
    n_iter=3,
    n_workers=None,
    correct_motion=True,
    mask=None,
    b0_thresh=50.0,
    verbose=True,
    field_model="linear",
    prealign=None,
):
    """Eddy-current and motion correction of one diffusion series.

    Every volume is predicted from the others, corrected against its
    prediction, and the two steps are repeated ``n_iter`` times. Each volume
    is corrected for the susceptibility field, its rigid motion and its eddy
    field in one resampling.

    Parameters
    ----------
    series : ndarray, shape (X, Y, Z, N)
        Raw diffusion series of one PE polarity.
    bvals : array-like, shape (N,)
        b-values.
    bvecs : array-like, shape (3, N) or (N, 3)
        Gradient directions.
    susc_field : ndarray, shape (X, Y, Z)
        Displacement along PE in voxels that corrects the series, as returned
        by ``sucor.sucor`` for the PE+ series (its negative
        for the PE- series). Zeros correct eddy currents and motion only.
    pe_axis : int
        Phase-encoding axis of the voxel array.
    voxel_sizes : sequence of 3 floats, optional
        Voxel sizes in mm, used when ``affine`` is not given.
    affine : array, shape (4, 4), optional
        Voxel-to-world affine of the series, used by the rigid registration.
        Default: the voxel sizes on the diagonal.
    n_iter : int, optional
        Number of prediction and correction rounds.
    n_workers : int, optional
        Worker processes, one volume each. Default: ``sucor.cpu_budget()``.
    correct_motion : bool, optional
        Estimate the rigid head motion of every volume. Without it only the
        eddy field is estimated.
    mask : ndarray of bool, shape (X, Y, Z), optional
        Voxels used for the prediction. Default: a threshold of the mean b0.
    b0_thresh : float, optional
        Volumes with a b-value below this are the b0 volumes of the default
        mask.
    field_model : {'linear', 'quadratic'}, optional
        Form of the eddy field in space.
    verbose : bool, optional
        Show a progress bar that counts the volumes of every round, and log a
        summary of each round.

    Returns
    -------
    corrected : ndarray, shape (X, Y, Z, N), float32
        Corrected series.
    bvecs_rot : ndarray, shape (3, N)
        Gradient directions rotated by the motion of their volume.
    info : dict
        ``iter_updates`` (mean absolute eddy displacement of every round),
        ``hyper`` (fitted Gaussian-process parameters), ``timing``,
        ``n_workers`` and ``field_model``.

    See Also
    --------
    eddy_correct_pair, sucor.sucor
    """
    from concurrent.futures import ProcessPoolExecutor
    import time

    series = np.asarray(series)  # volumes go to float64 one at a time
    X, Y, Z, N = series.shape
    pe_axis = _S._check_pe_axis(pe_axis)
    bvecs = np.asarray(bvecs, dtype=np.float64)
    if bvecs.shape[0] != 3:
        bvecs = bvecs.T
    if affine is None:  # only the voxel sizes matter to the registration
        affine = np.eye(4) if voxel_sizes is None else np.diag([float(v) for v in voxel_sizes] + [1.0])
    if n_iter < 1:
        raise ValueError(f"n_iter must be at least 1, not {n_iter!r}")
    if field_model not in ("linear", "quadratic"):
        raise ValueError(
            f'field_model must be "linear" or "quadratic", not {field_model!r}'
        )
    susc = np.ascontiguousarray(susc_field, dtype=np.float64)
    if prealign is not None:
        prealign = np.ascontiguousarray(prealign, dtype=np.float64)

    if n_workers is None:
        n_workers = _S.cpu_budget()
    n_workers = max(1, min(int(n_workers), N))
    mpctx = worker_process_context()  # fork unless unsafe (old macOS)
    use_fork = n_workers > 1 and mpctx.get_start_method() == "fork"
    is_b0 = np.asarray(bvals) <= b0_thresh
    ctx = {
        "is_b0": is_b0,
        "n_b0": int(is_b0.sum()),
        "pe_axis": pe_axis,
        "susc_field": susc,
        "affine": affine,
        "prealign": prealign,
        "correct_motion": correct_motion,
        "field_model": field_model,
    }
    _context_fields(ctx)  # the field's PE gradient, once
    info = {"iter_updates": [], "n_workers": n_workers, "field_model": field_model}

    # Built once here so that forked workers share it: the polynomial basis.
    sh_last = tuple(np.moveaxis(np.empty((X, Y, Z), dtype=bool), pe_axis, -1).shape)
    _poly_basis(sh_last, field_model)
    if field_model == "quadratic":
        _poly_basis_edges(sh_last, field_model)

    d_shape = _downsampled_shape((X, Y, Z))
    blocks = _SharedBlocks(named=not use_fork)
    sc0_d = None
    spec = None
    timing = info["timing"] = {"init": 0.0, "gp": [], "volumes": []}
    ex = None
    if n_workers > 1:
        _POOL_LOCK.acquire()
    try:
        if n_workers > 1:
            corrected = blocks.new("corrected", series.shape, np.float32)
            pred = blocks.new("pred", (N, X, Y, Z), np.float32)
            if correct_motion:
                sc0_d = blocks.new("sc0_d", (N,) + d_shape, np.float64)
            if not use_fork:
                # spawned workers do not inherit the raw series: share a copy
                blocks.new("series", series.shape, series.dtype)[...] = series
                spec = blocks.spec()
        else:
            corrected = np.empty(series.shape, dtype=np.float32)
            pred = np.zeros((N, X, Y, Z), dtype=np.float32)
            if correct_motion:
                sc0_d = np.empty((N,) + d_shape, dtype=np.float64)
        state = _POOL if n_workers > 1 else {}
        state.update(series=series, corrected=corrected, pred=pred, sc0_d=sc0_d)
        t0 = time.time()
        if n_workers > 1:
            ex = ProcessPoolExecutor(
                max_workers=n_workers,
                mp_context=mpctx,
                initializer=_volume_worker_init,
                initargs=(ctx, spec),
            )

        # First pass: correct every volume for susceptibility only (plus prealign).
        def progress(volumes, description):
            """``volumes`` behind a bar that counts them, if ``verbose`` and tqdm is installed."""
            if not verbose:
                return volumes
            try:
                from tqdm import tqdm
            except ImportError:
                return volumes
            return tqdm(volumes, total=N, desc=description)

        if ex is not None:
            first_pass = ex.map(
                _correct_volume_susceptibility_only, range(N), chunksize=1
            )
            list(progress(first_pass, "Susceptibility"))
        else:
            for v in progress(range(N), "Susceptibility"):
                _correct_volume_susceptibility_only(v, sh=state, ctx=ctx)
        if mask is None:
            b0 = corrected[..., is_b0]
            ref = b0.mean(-1) if b0.size else corrected.mean(-1)
            mask = ref > 0.08 * ref.max()
        midx = np.flatnonzero(np.asarray(mask, dtype=bool).reshape(-1))
        timing["init"] = time.time() - t0

        if prealign is None:
            bvecs_rot = bvecs.copy()
        else:
            bvecs_rot = _bvec_rotation(prealign, affine) @ bvecs
        for it in range(n_iter):
            t0 = time.time()
            with _S._blas_single_thread_ctx():
                loo, hyper = _gp_leave_one_out(
                    _masked_signal(corrected, midx), bvals, bvecs_rot * ~is_b0
                )
            for v in range(N):  # zero outside the mask from the start
                pred[v].reshape(-1)[midx] = loo[v]
            del loo
            t_gp = time.time() - t0
            t1 = time.time()
            round_name = f"Eddy and motion {it + 1}/{n_iter}"
            if ex is not None:
                results = ex.map(_correct_volume_in_worker, range(N), chunksize=1)
                res = list(progress(results, round_name))
            else:
                volumes = progress(range(N), round_name)
                res = _S._blas_single_thread(
                    lambda volumes=volumes: [
                        _correct_volume_in_worker(v, sh=state, ctx=ctx) for v in volumes
                    ]
                )()
            upd = 0.0
            for v, R, mean_u in res:
                if np.linalg.norm(bvecs[:, v]) > 1e-6:
                    bvecs_rot[:, v] = R @ bvecs[:, v]
                upd += mean_u
            upd /= N
            info["iter_updates"].append(upd)
            timing["gp"].append(t_gp)
            timing["volumes"].append(time.time() - t1)
            if verbose:
                print(
                    f"  eddy iter {it + 1}/{n_iter}: GP {t_gp:.1f}s, "
                    f"volumes {time.time() - t1:.1f}s ({n_workers}w), "
                    f"mean|eddy|={upd:.3f}"
                )
        if blocks:
            corrected = corrected.copy()  # out of the shared memory
    finally:
        if ex is not None:
            ex.shutdown()
        with _CACHE_LOCK:
            _CACHE.clear()
        pred = sc0_d = state = None  # let go of the shared memory before freeing it
        if n_workers > 1:
            _POOL.clear()
            _VOL_CTX.clear()
            _POOL_LOCK.release()
        blocks.release()
    info["hyper"] = hyper
    return corrected, bvecs_rot, info


def mean_b0_pair(data_plus, data_minus, bvals_plus, bvals_minus):
    """Mean b0 volume of each series of an opposite-PE pair.

    A volume counts as a b0 when its b-value is within 100 of the smallest
    b-value of either series.

    Parameters
    ----------
    data_plus, data_minus : ndarray, shape (X, Y, Z, N)
        The two diffusion series.
    bvals_plus, bvals_minus : array-like
        Their b-values.

    Returns
    -------
    b0_plus, b0_minus : ndarray, shape (X, Y, Z), float64
        Mean b0 of each series, for ``sucor.sucor``.
    """
    plus_full, minus_full = data_plus, data_minus
    bvals_plus, bvals_minus = np.asarray(bvals_plus), np.asarray(bvals_minus)
    thr = float(min(bvals_plus.min(), bvals_minus.min())) + 100.0
    return (
        np.asarray(plus_full)[..., bvals_plus < thr].mean(-1).astype(np.float64, copy=False),
        np.asarray(minus_full)[..., bvals_minus < thr].mean(-1).astype(np.float64, copy=False),
    )


def eddy_correct_pair(
    data_plus,
    data_minus,
    bvals_plus,
    bvecs_plus,
    bvals_minus,
    bvecs_minus,
    field,
    pe_axis,
    voxel_sizes,
    affine=None,
    minus_affine=None,
    n_iter=2,
    n_workers=None,
    verbose=True,
):
    """Eddy-current, motion and susceptibility correction of an opposite-PE pair.

    Runs ``eddy_correct_series`` on each series. The PE- series is first
    moved onto the PE+ grid by ``minus_affine``, so both corrected series are
    on the PE+ grid.

    Parameters
    ----------
    data_plus, data_minus : ndarray, shape (X, Y, Z, N)
        The two raw diffusion series, on the same grid. They may have
        different numbers of volumes.
    bvals_plus, bvals_minus : array-like
        Their b-values.
    bvecs_plus, bvecs_minus : array-like, shape (3, N) or (N, 3)
        Their gradient directions.
    field : ndarray, shape (X, Y, Z)
        Susceptibility field on the PE+ grid, from
        ``sucor.sucor``. The PE- series gets its negative.
    pe_axis : int
        Phase-encoding axis of the voxel array.
    voxel_sizes : sequence of 3 floats
        Voxel sizes in mm.
    affine : array, shape (4, 4), optional
        Voxel-to-world affine of the PE+ series. Default: the voxel sizes on
        the diagonal.
    minus_affine : array, shape (4, 4), optional
        Rigid motion between the two acquisitions: ``info["minus_affine"]``
        of the ``sucor.sucor`` call. None if there is none.
    n_iter : int, optional
        Number of prediction and correction rounds.
    n_workers : int, optional
        Worker processes, one volume each. Default: ``sucor.cpu_budget()``.
    verbose : bool, optional
        Show a progress bar that counts the volumes of every round, and log a
        summary of each round.

    Returns
    -------
    corrected_plus, corrected_minus : ndarray, float32
        The two corrected series, both on the PE+ grid.
    bvecs_plus_rot, bvecs_minus_rot : ndarray, shape (3, N)
        Their gradient directions, rotated by the motion of each volume.

    See Also
    --------
    eddy_correct_series, mean_b0_pair, sucor.sucor
    """
    pe_axis = _S._check_pe_axis(pe_axis)
    plus_full, minus_full = np.asarray(data_plus), np.asarray(data_minus)
    voxel_size = _S._float_voxel_sizes(voxel_sizes)
    field_minus, prealign = np.asarray(field), None
    if minus_affine is not None:
        A = np.asarray(minus_affine, dtype=np.float64)
        prealign = _S._voxel_affine(A, voxel_size)
        field_minus = _S._field_in_moving_frame(field_minus, A, voxel_size)
        field_minus, _ = _S._remove_folds(field_minus, pe_axis)
    kw = {
        "affine": affine,
        "n_iter": n_iter,
        "n_workers": n_workers,
        "correct_motion": True,
        "verbose": verbose,
    }
    if verbose:
        print(f"PE+ series, {plus_full.shape[-1]} volumes")
    plus_ec, rot_plus, _ = eddy_correct_series(
        plus_full, bvals_plus, bvecs_plus, field, pe_axis, voxel_size, **kw
    )
    if verbose:
        print(f"PE- series, {minus_full.shape[-1]} volumes")
    minus_ec, rot_minus, _ = eddy_correct_series(
        minus_full,
        bvals_minus,
        bvecs_minus,
        -np.asarray(field_minus),
        pe_axis,
        voxel_size,
        prealign=prealign,
        **kw,
    )
    return plus_ec, minus_ec, rot_plus, rot_minus
