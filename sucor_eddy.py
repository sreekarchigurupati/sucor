"""Eddy-current and motion correction of a diffusion series, without a reference scan.

Every volume is compared with a prediction of that same volume, made from all the other volumes
by a Gaussian process over the gradient directions and b-values. The prediction has the contrast
of the volume it predicts, so a high-b volume is never registered to a b0. For each volume the
code estimates a rigid motion and a displacement field along PE for the eddy currents (linear in
space by default, or quadratic), and corrects the volume for the susceptibility field, the
motion and the eddy field. Prediction and estimation are repeated a few times.

The Gaussian process has no settings to choose: its parameters are fitted to each dataset by
maximising the marginal likelihood.
"""
from __future__ import annotations

import contextlib
import os
import sys

import numpy as np


# ============================================================================
# Gaussian-process q-space predictor
# ============================================================================

def _angular_gram(bvecs):
    """Angle between every pair of gradient directions, ignoring their sign (g and -g count as the
    same direction).

    Returns theta[i, j] = arccos(|<g_i, g_j>|) in radians. Volumes without a direction (b0) have
    no meaningful angle; the caller relates them to other volumes by b-value alone."""
    g = np.asarray(bvecs, dtype=np.float64)
    if g.shape[0] == 3:
        g = g.T                                   # -> (N, 3)
    norm = np.linalg.norm(g, axis=1, keepdims=True)
    unit = g / np.where(norm > 1e-8, norm, 1.0)
    dots = np.clip(np.abs(unit @ unit.T), 0.0, 1.0)
    theta = np.arccos(dots)
    return theta, (norm[:, 0] > 1e-8)             # theta, is_directional


def _qspace_kernel(theta, bvals, is_dir, l_ang, l_b, mix):
    """How strongly the signals of two volumes are related (the covariance, for unit signal
    variance).

    k(i,j) = [ (1-mix) + mix * exp(-theta^2 / (2 l_ang^2)) ] * exp(-(b_i-b_j)^2 / (2 l_b^2))

    ``mix`` sets the weight of the angular term, which applies only when both volumes have a
    direction; pairs that involve a b0 are related by b-value alone. `theta` already ignores the
    sign of the directions."""
    b = np.asarray(bvals, dtype=np.float64)
    db = (b[:, None] - b[None, :]) / max(l_b, 1e-6)
    bterm = np.exp(-0.5 * db * db)
    ang = np.exp(-0.5 * (theta / max(l_ang, 1e-6)) ** 2)
    # the angular term applies only when both volumes have a gradient direction
    dd = is_dir[:, None] & is_dir[None, :]
    ater = np.where(dd, (1.0 - mix) + mix * ang, 1.0)
    return ater * bterm


def _fit_gp_hyperparams(S_sub, theta, bvals, is_dir):
    """Fit (l_ang, l_b, mix, noise) by maximising the marginal likelihood.

    The kernel is the same for every voxel, so the likelihood of a sample of voxels depends only
    on K and on the matrix G = S_sub @ S_sub.T / n_vox. The signal variance has a closed form.
    Returns a dict of the fitted values.
    """
    from scipy.optimize import minimize
    N = S_sub.shape[0]
    nv = S_sub.shape[1]
    G = (S_sub @ S_sub.T) / nv                    # (N, N) empirical covariance

    def nll(logp):
        l_ang, l_b, noise = np.exp(logp[0]), np.exp(logp[1]), np.exp(logp[2])
        mix = 1.0 / (1.0 + np.exp(-logp[3]))      # sigmoid -> (0,1)
        K = _qspace_kernel(theta, bvals, is_dir, l_ang, l_b, mix)
        K = K + noise * np.eye(N)
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return 1e12
        # profile signal variance s2 = tr(K^{-1} G) / N ; NLL up to const:
        #   N/2 logdet K + nv*N/2 log(s2) + const
        Kinv_G = np.linalg.solve(K, G)
        s2 = np.trace(Kinv_G) / N
        if not np.isfinite(s2) or s2 <= 0:
            return 1e12
        logdet = 2.0 * np.log(np.diag(L)).sum()
        return 0.5 * logdet + 0.5 * N * np.log(s2)

    # starting point: angular scale 0.5 rad, b-value scale from the spread of the b-values,
    # small noise
    b_spread = max(np.std(bvals), 1.0)
    x0 = np.array([np.log(0.5), np.log(b_spread), np.log(0.05), 0.0])
    bounds = [(np.log(0.1), np.log(2.0)), (np.log(b_spread * 0.2), np.log(b_spread * 5)),
              (np.log(1e-3), np.log(1.0)), (-4.0, 4.0)]
    res = minimize(nll, x0, method="L-BFGS-B", bounds=bounds)
    p = res.x
    return {"l_ang": float(np.exp(p[0])), "l_b": float(np.exp(p[1])),
            "noise": float(np.exp(p[2])), "mix": float(1.0 / (1.0 + np.exp(-p[3])))}


def _masked_signal(signal, midx):
    """The masked voxels of an (X, Y, Z, N) series in float64, as (N, n_vox). The memory layout is
    that of ``np.asarray(signal, float64)[mask].T`` (the last digits of the results below depend
    on it), but the 4-D float64 copy is never made."""
    N = signal.shape[-1]
    return np.ascontiguousarray(signal).reshape(-1, N)[midx].astype(np.float64, copy=False).T


def _gp_leave_one_out(S, bvals, bvecs, max_fit_voxels=4000, rng_seed=0):
    """Predict every DWI volume from all the other volumes (leave-one-out Gaussian process).

    ``S`` is the masked signal (N, n_vox); it is overwritten. The kernel parameters are fitted
    on a random sample of at most ``max_fit_voxels`` voxels. Returns (loo (N, n_vox), hyper).

    The covariance K is the same for every voxel, so it is factored once and the predictions of
    all volumes come from one solve and one matrix product (Rasmussen & Williams, eq. 5.12): loo
    = mu + (S - mu) - alpha / diag(Kinv), alpha = Kinv @ (S - mu)."""
    N = S.shape[0]
    mu = S.mean(axis=0, keepdims=True)            # per-voxel mean over volumes
    Sc = np.subtract(S, mu, out=S)                # centred
    del S

    theta, is_dir = _angular_gram(bvecs)
    nv = Sc.shape[1]
    rng = np.random.default_rng(rng_seed)
    idx = rng.choice(nv, size=min(max_fit_voxels, nv), replace=False)
    hyper = _fit_gp_hyperparams(Sc[:, idx], theta, bvals, is_dir)

    K = _qspace_kernel(theta, bvals, is_dir, hyper["l_ang"], hyper["l_b"], hyper["mix"])
    K = K + hyper["noise"] * np.eye(N)
    Kinv = np.linalg.inv(K)
    diag = np.diag(Kinv)[:, None]                 # (N, 1)
    loo = Kinv @ Sc                               # alpha, (N, n_vox)
    loo /= diag
    np.subtract(Sc, loo, out=loo)                 # LOO residual prediction (centred)
    del Sc
    loo += mu                                     # add the per-voxel mean back
    return loo, hyper


# ============================================================================
# Per-volume eddy PE-displacement field (aligns one volume to its prediction)
# ============================================================================

import sucor as _S                                  # reuse the transport machinery


def _decompose_affine(aff, pe_axis):
    """Split a 4x4 voxel-space transform into a rigid part (rotation and translation, used for the
    motion and to rotate the b-vectors) and one number for the eddy currents (the stretch along
    PE).

    The 3x3 part is factored as R @ S, with R a rotation and S a symmetric stretch (polar
    decomposition). The rigid part keeps R and the translation; the eddy number is S[pe, pe] -
    1.
    """
    from scipy.linalg import polar
    A = np.asarray(aff, dtype=np.float64)
    R, S = polar(A[:3, :3])          # lin = R @ S
    if np.linalg.det(R) < 0:         # guard against reflection
        R[:, 0] *= -1.0
        S[0, :] *= -1.0
    rigid = np.eye(4)
    rigid[:3, :3] = R
    rigid[:3, 3] = A[:3, 3]
    eddy_lin = float(S[pe_axis, pe_axis] - 1.0)
    return rigid, eddy_lin


_ACCELERATE = "/System/Library/Frameworks/Accelerate.framework/Accelerate"


def _accelerate_blas_setter():
    """Apple Accelerate's BLASSetThreading (macOS 15+), or None elsewhere."""
    if sys.platform != "darwin":
        return None
    try:
        import ctypes
        fn = ctypes.CDLL(_ACCELERATE).BLASSetThreading
    except (OSError, AttributeError):
        return None
    fn.argtypes, fn.restype = [ctypes.c_int], ctypes.c_int
    return fn


def worker_process_context():
    """How the per-volume worker processes are started.

    Forked where that is safe (nothing is imported again, and arrays are shared without
    copying), spawned otherwise. On macOS, some matrix products of Apple's Accelerate library
    run through Grand Central Dispatch; once the parent has made one, the same call crashes in a
    forked child. Forked workers are safe only if they can switch Accelerate to one thread
    (``worker_blas_single_thread``), which needs macOS 15.
    """
    import multiprocessing as mp
    try:
        fork = mp.get_context("fork")
    except ValueError:
        return mp.get_context()
    if sys.platform == "darwin" and _accelerate_blas_setter() is None:
        return mp.get_context("spawn")
    return fork


def worker_blas_single_thread():
    """Limit BLAS to one thread inside a pool worker (each worker has its own volume, so more
    threads would only compete). The environment variables cover OpenBLAS, MKL and OpenMP
    libraries loaded later. Accelerate is switched directly, which also keeps forked workers on
    macOS safe (see ``worker_process_context``). Call it only in workers: in the parent it would
    slow the caller's own BLAS."""
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[_v] = "1"
    setter = _accelerate_blas_setter()
    if setter is not None:
        setter(1)                                     # BLAS_THREADING_SINGLE_THREADED
    _S.torch.set_num_threads(1)                       # the pool parallelises over volumes
    _S.configure_threads(1)                           # and so do SuCor's own threads
    # DIPY read its default thread count from OMP_NUM_THREADS when dipy.utils.omp was imported.
    # If the caller imported DIPY before the workers were forked, that was in the parent: set
    # it here too, or the registration of every volume runs on all the cores.
    with contextlib.suppress(Exception):
        from dipy.utils import omp
        if hasattr(omp, "set_default_threads"):
            omp.set_default_threads(1)
        else:
            omp.default_threads = 1


def _progress(volumes, total, description, verbose):
    """``volumes`` behind a progress bar that counts them, if ``verbose`` and tqdm is installed
    (it comes with DIPY); ``volumes`` as it is otherwise."""
    if not verbose:
        return volumes
    try:
        from tqdm import tqdm
    except ImportError:
        return volumes
    return tqdm(volumes, total=total, desc=description)


def _edges_from_centers(field_centers, n):
    """(N, n) centre field -> (N, n+1) edge field (SuCor's convention)."""
    fr = field_centers.reshape(-1, n)
    ue = np.empty((fr.shape[0], n + 1))
    ue[:, 1:-1] = 0.5 * (fr[:, :-1] + fr[:, 1:])
    ue[:, 0] = fr[:, 0]
    ue[:, -1] = fr[:, -1]
    return ue


# Arrays that depend only on the grid (voxel coordinates, polynomial basis). They are built once
# and reused for every volume, one entry per kind: {kind: (key, array)}. ``eddy_correct_series``
# fills this before it starts its worker processes, which then share the arrays, and empties it
# at the end.
_CACHE = {}


def _cached_array(kind, key, build):
    """The array of ``kind`` for ``key`` from ``_CACHE``; ``build()`` makes it when the stored
    one is for another key."""
    hit = _CACHE.get(kind)
    if hit is None or hit[0] != key:
        hit = _CACHE[kind] = (key, build())
    return hit[1]


def _poly_basis(sh, order):
    """Polynomial basis (Nvox, k) of a PE-last volume shape."""
    def build():
        cn = [((np.arange(s) - s / 2.0) / (s / 2.0)) for s in sh]
        grids = np.meshgrid(*cn, indexing="ij")
        cols = [np.ones(int(np.prod(sh)))] + [g.ravel() for g in grids]
        if order == "quadratic":
            d = len(sh)
            cols += [(grids[i] * grids[j]).ravel() for i in range(d) for j in range(i, d)]
        return np.stack(cols, axis=1)                  # (Nvox, k)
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


def _row_start_index(n_rows, n):
    """Flat index of the first CDF entry of each of n_rows lines (a prefix of the longest
    one built so far for this n)."""
    hit = _CACHE.get("row_base")
    if hit is None or hit[0] != n or hit[1].shape[0] < n_rows:
        hit = _CACHE["row_base"] = (n, (np.arange(n_rows, dtype=np.intp) * (n + 1))[:, None])
    return hit[1][:n_rows]


def _pullback_cdf(cdf, mapped_edges, n):
    """``sucor._pullback_batch`` given the lines' CDF (``sucor._cdf_batch``), bit for bit.

    The voxel edges are at j - 0.5, so the edge to the left of a mapped edge is found by
    rounding, not by a search (corrected where rounding ``me + 0.5`` crosses an integer). The
    distance from that edge is the interpolation weight, and the two CDF values are looked up by
    flat index."""
    me = np.clip(mapped_edges, -0.5, n - 0.5)
    k = np.floor(me + 0.5)
    k -= (k - 0.5) > me
    np.minimum(k, n - 1, out=k)
    flat = k.astype(np.intp)
    flat += _row_start_index(cdf.shape[0], n)
    k -= 0.5
    w = np.subtract(me, k, out=me)
    cf = cdf.reshape(-1)
    c_l = cf.take(flat)
    flat += 1
    c_r = cf.take(flat)
    c_r -= c_l
    c_r *= w
    c_r += c_l
    return np.abs(np.diff(c_r, axis=1))


def _least_squares(A, b):
    """Least-squares solution of A x = b for a tall A (voxels x 4 or 10)."""
    return np.linalg.lstsq(A, b, rcond=None)[0]


def _register_low_order_field(a, p, n, edges, order, mask_last, n_gn=3, cdf=None):
    """Estimate a low-order eddy field along PE by registration: find the few polynomial
    coefficients for which the resampled acquired volume is closest to the prediction. A large
    displacement makes the fit worse, so the field stays bounded, unlike transport, which turns
    differences in contrast and noise into large displacements.

    Solved by Gauss-Newton steps. The eddy field is small, so pullback(acq, e+u) ~= warped - du
    . d(warped)/dPE, and each step is a weighted least-squares solve in closed form. This takes
    about ``n_gn`` resamplings where a general-purpose solver needs about 40, and it is the step
    that decides the speed.

    ``cdf``: ``sucor._cdf_batch`` of the acquired lines, if the caller has it. Only the PE lines
    that hold a masked voxel are resampled during the fit, the basis is cached per shape, and
    the quadratic derivative is formed on the masked voxels only. None of this changes the
    numbers.
    """
    sh = a.shape                                       # (*other, n), PE last
    B = _poly_basis(sh, order)                         # (Nvox, k)
    k = B.shape[1]
    a_lines = a.reshape(-1, n)
    midx = np.flatnonzero(mask_last.reshape(-1))
    if midx.size < k + 1:                              # too little brain signal
        return np.zeros(sh)
    if cdf is None:
        cdf = _S._cdf_batch(a_lines)
    n_lines = a_lines.shape[0]
    line = midx // n                                   # PE line of every masked voxel
    rows = np.flatnonzero(mask_last.reshape(-1, n).any(axis=1))
    if rows.size < 0.9 * n_lines:
        # fit on the lines that hold a masked voxel: positions of the masked voxels there
        new_row = np.empty(n_lines, dtype=np.intp)
        new_row[rows] = np.arange(rows.size)
        m_sub = midx + (new_row[line] - line) * n
        cdf_fit = cdf[rows]
    else:
        rows, m_sub, cdf_fit = None, midx, cdf
    p_m = p.reshape(-1)[midx]
    edge_row = edges[None, :]

    def pull(u_c):
        """Pullback of the fitted lines through the centre field u_c (all lines)."""
        return _pullback_cdf(cdf_fit, edge_row + _edges_from_centers(u_c if rows is None else u_c[rows], n), n)

    coef = np.zeros(k)
    if order == "quadratic":
        # This fit resamples each line by its mapped voxel edges, so its derivative includes the
        # change in voxel width, which the linear fit below leaves out.
        BE = _poly_basis_edges(sh, order)
        e_lo = midx + line                             # row of BE: left edge of each masked voxel
        be_lo = BE[e_lo]
        be_hi = BE[e_lo + 1]
        a_flat = a_lines.reshape(-1)
        line_n = line * n
        displacement = updated = None                  # those of the accepted coefficients
        for _ in range(n_gn):
            if displacement is None:
                displacement = (B @ coef).reshape(-1, n)
                updated = pull(displacement)
            pos_flat = (edge_row + _edges_from_centers(displacement, n)).reshape(-1)
            rhs_m = p_m - updated.reshape(-1)[m_sub]
            old_error = np.mean(rhs_m ** 2)
            cols = []
            for e in (e_lo, e_lo + 1):                 # acquired sample at the mapped edge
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
        return (B @ coef).reshape(sh) if displacement is None else displacement.reshape(sh)
    Bm = B[midx]
    for _ in range(n_gn):
        warped = pull((B @ coef).reshape(-1, n))
        # The linear fit approximates the derivative by the image gradient.
        g = np.gradient(warped, axis=1).reshape(-1)
        A = g[m_sub, None] * Bm
        rhs = p_m - warped.reshape(-1)[m_sub]
        dcoef = _least_squares(A, rhs)
        if not np.all(np.isfinite(dcoef)):
            break
        coef = coef + dcoef
    return (B @ coef).reshape(sh)


def estimate_volume_eddy_field(acq, pred, pe_axis, field_model="linear"):
    """Estimate the eddy field along PE that brings one acquired volume onto its prediction, and
    return the corrected volume.

    The field is low-order in space (``field_model``: "linear" or "quadratic") and is fitted by
    registration (``_register_low_order_field``). Transport between the volume and its
    prediction failed on real data (fields of about 48 voxels), because the two differ in
    contrast and noise.

    Returns (corrected, field_centers), with field_centers PE last.
    """
    if field_model not in ("linear", "quadratic"):
        raise ValueError(f'field_model must be "linear" or "quadratic", not {field_model!r}')
    a = np.clip(np.ascontiguousarray(np.moveaxis(np.asarray(acq, float), pe_axis, -1)), 0.0, None)
    p = np.clip(np.ascontiguousarray(np.moveaxis(np.asarray(pred, float), pe_axis, -1)), 0.0, None)
    n = a.shape[-1]
    edges = np.arange(n + 1, dtype=np.float64) - 0.5
    # One CDF of the acquired lines serves the fit and the final resampling.
    cdf = _S._cdf_batch(a.reshape(-1, n))
    field = _register_low_order_field(a, p, n, edges, field_model, p > 0.05 * p.max(), cdf=cdf)
    c_lines = _pullback_cdf(cdf, edges[None, :] + _edges_from_centers(field, n), n)
    corrected = np.moveaxis(c_lines.reshape(a.shape), -1, pe_axis)
    out_dtype = np.asarray(acq).dtype
    if np.issubdtype(out_dtype, np.integer):
        lim = np.iinfo(out_dtype)
        corrected = np.clip(np.rint(corrected), lim.min, lim.max)
    return corrected.astype(out_dtype, copy=False), field


# ============================================================================
# Outer loop: GP-predict -> per-volume rigid + eddy field -> resample -> iterate
# ============================================================================

_VOL_CTX = {}

# Large arrays of a series, shared with the pool that ``eddy_correct_series`` keeps for all
# iterations. With worker processes the arrays are in shared memory (``_SharedBlocks``), so no
# volume is copied between processes. Keys: series, corrected (X, Y, Z, N); pred, sc0_d (N,
# ...), volume first so that a worker reads its volume from one block of memory.
_POOL = {}

# The shared-memory blocks a spawned worker has attached to, kept open for as long as the worker
# uses the arrays in ``_POOL``.
_ATTACHED = []


class _SharedBlocks:
    """Named shared-memory blocks holding arrays that the parent and its worker processes read
    and write (``multiprocessing.shared_memory``).

    Forked workers inherit the arrays. Spawned workers, which is what Windows and older macOS
    use, attach to the blocks by name (``attach``)."""

    def __init__(self):
        self._blocks = {}

    def new(self, key, shape, dtype):
        """A zero-filled array of ``shape`` and ``dtype`` in a new block."""
        from multiprocessing import shared_memory
        dtype = np.dtype(dtype)
        nbytes = int(np.prod(shape)) * dtype.itemsize
        shm = shared_memory.SharedMemory(create=True, size=max(nbytes, 1))
        self._blocks[key] = (shm, tuple(shape), dtype.str)
        arr = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
        arr.fill(0)
        return arr

    def spec(self):
        """What a worker needs to attach: ``{key: (name, shape, dtype)}``."""
        return {key: (shm.name, shape, dtype) for key, (shm, shape, dtype) in self._blocks.items()}

    def __bool__(self):
        return bool(self._blocks)

    def release(self):
        """Free the blocks. Arrays that still point into one keep it mapped until they are gone,
        but its name is removed now."""
        for shm, _, _ in self._blocks.values():
            with contextlib.suppress(BufferError):
                shm.close()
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


def _volume_worker_init(ctx, spec=None):
    """Set up a pool worker: one BLAS thread (the workers already use every core, one volume
    each), then the context. ``spec``: the shared arrays a spawned worker attaches to; None in a
    forked worker, which has inherited them in ``_POOL``."""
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
    float64; computed once per context (the gradient is a central difference along PE)."""
    f = c.get("_fields")
    if f is None:
        susc = np.ascontiguousarray(c["susc_field"], dtype=np.float64)
        f = c["_fields"] = (susc, np.ascontiguousarray(np.gradient(susc, axis=c["pe_axis"])))
    return f


def _voxel_grid(shape):
    """Voxel coordinates (3, Nvox) of a grid."""
    return _cached_array("grid", tuple(shape),
                   lambda: np.indices(shape, dtype=np.float64).reshape(3, -1))


def _joint_resample(raw_vol, susc, susc_grad, A, pe_axis):
    """Correct a raw volume for motion and susceptibility in one trilinear interpolation.

    Each voxel x of the output grid is moved by the motion ``A`` (voxel space) to x1, then along
    PE by the susceptibility field at x1. The raw volume is sampled there and multiplied by |1 +
    d(field)/d(pe)| at x1. ``A`` None means no motion; the field and its gradient are then used
    as stored, without interpolating them. ``susc`` and ``susc_grad`` (the field's PE gradient,
    the same for every volume): C-contiguous float64."""
    from scipy.ndimage import map_coordinates
    shape = raw_vol.shape
    grid = _voxel_grid(shape)
    if A is None:
        x_raw = grid.copy()
        f_at, g_at = susc.reshape(-1), susc_grad.reshape(-1)
    else:
        x_raw = A[:3, :3] @ grid + A[:3, 3:4]
        f_at = map_coordinates(susc, x_raw, order=1, mode="nearest")
        g_at = map_coordinates(susc_grad, x_raw, order=1, mode="nearest")
    x_raw[pe_axis] += f_at
    sampled = map_coordinates(raw_vol, x_raw, order=1, mode="nearest")
    return (sampled * np.abs(1.0 + g_at)).reshape(shape)


_RIGID_DS = 2      # rigid motion is estimated on volumes downsampled by this factor


def _downsample(vol):
    """``vol`` on a grid ``_RIGID_DS`` times coarser (linear interpolation)."""
    from scipy.ndimage import zoom
    return zoom(vol, 1.0 / _RIGID_DS, order=1)


def _correct_volume_susceptibility_only(v):
    """Correct raw volume v for susceptibility only (no motion, no eddy field). The result does not
    change between iterations, so it is computed once: it is the first ``corrected`` volume, and
    its downsampled copy is the image that the rigid registration moves in every iteration.
    Reads and writes _POOL."""
    sh = _POOL
    susc, grad = _context_fields(_VOL_CTX)
    raw_v = sh["series"][..., v].astype(np.float64)
    s0 = _joint_resample(raw_v, susc, grad, None, _VOL_CTX["pe_axis"])
    sh["corrected"][..., v] = s0                      # cast to float32 on assignment
    if sh["sc0_d"] is not None:
        sh["sc0_d"][v] = _downsample(s0)
    return v


def _correct_volume(c, raw_v, pred_v, sc0_d):
    """Rigid motion + eddy PE field of one volume against its GP prediction.
    ``sc0_d``: the downsampled susceptibility-only volume, or None to compute it.
    Returns (corrected volume (float64), rotation, mean |eddy field|)."""
    pe, affine = c["pe_axis"], c["affine"]
    susc, grad = _context_fields(c)
    raw_v = raw_v.astype(np.float64)
    if c["do_rigid"]:
        if sc0_d is None:
            sc0_d = _downsample(_joint_resample(raw_v, susc, grad, None, pe))
        import logging
        from dipy.align import affine_registration
        logging.getLogger("dipy").setLevel(logging.ERROR)
        try:
            # The head motion is one rigid transform in world space, so it is estimated on
            # volumes downsampled by ``_RIGID_DS`` (about 8 times fewer voxels, about 8 times
            # faster) and applied at full resolution. This registration is the slowest step per
            # volume.
            ds = _RIGID_DS
            pred_d = _downsample(pred_v)
            aff_d = affine.copy()
            aff_d[:3, :3] = affine[:3, :3] * ds        # coarser voxels
            _, A_world = affine_registration(
                sc0_d, pred_d, moving_affine=aff_d, static_affine=aff_d,
                pipeline=["center_of_mass", "translation", "rigid"],
                level_iters=[100, 30], sigmas=[1.5, 0.0],
                factors=[2, 1], ret_metric=False)
            A_vox = np.linalg.inv(affine) @ A_world @ affine   # world->full-res voxel
        except Exception:
            A_vox = np.eye(4)
        rigid, _ = _decompose_affine(A_vox, pe)
        R = rigid[:3, :3].copy()
    else:
        A_vox = None                                 # identity
        R = np.eye(3)
    sc = _joint_resample(raw_v, susc, grad, A_vox, pe)           # rigid+susceptibility
    corrected_v, eddy_field = estimate_volume_eddy_field(
        sc, pred_v, pe, field_model=c["field_model"])
    return corrected_v, R, float(np.abs(eddy_field).mean())


def _correct_volume_in_worker(v):
    """Correct volume ``v`` for ``eddy_correct_series`` (``_correct_volume``). The arrays come
    from ``_POOL`` and the corrected volume is written there."""
    sh = _POOL
    sc0_d = None if sh["sc0_d"] is None else sh["sc0_d"][v]
    corrected_v, R, mean_u = _correct_volume(_VOL_CTX, sh["series"][..., v], sh["pred"][v], sc0_d)
    sh["corrected"][..., v] = corrected_v             # cast to float32 on assignment
    return v, R, mean_u


def eddy_correct_series(series, bvals, bvecs, susc_field, pe_axis, voxel_sizes,
                        affine=None, n_iter=3, n_workers=None, do_rigid=True,
                        mask=None, b0_thresh=50.0, verbose=True, field_model="linear"):
    """Eddy-current and motion correction of one series: predict every volume, correct it against
    its prediction, and repeat.

    series : (X, Y, Z, N) raw DWI (one PE direction, or the combined series).
    susc_field : 3-D displacement along PE (corrected -> raw), in the orientation of the series,
        from SuCor. Pass zeros to correct eddy currents and motion only.
    field_model : "linear" (default) or "quadratic", the form of the eddy field in space.

    Returns (corrected, bvecs_rot, info).
    """
    import time
    from concurrent.futures import ProcessPoolExecutor
    series = np.asarray(series)                       # volumes go to float64 one at a time
    X, Y, Z, N = series.shape
    bvecs = np.asarray(bvecs, dtype=np.float64)
    if bvecs.shape[0] != 3:
        bvecs = bvecs.T
    if affine is None:
        affine = np.eye(4)
    if field_model not in ("linear", "quadratic"):
        raise ValueError(f'field_model must be "linear" or "quadratic", not {field_model!r}')
    susc = np.ascontiguousarray(susc_field, dtype=np.float64)

    if n_workers is None:
        n_workers = _S.cpu_budget()
    n_workers = max(1, min(int(n_workers), N))
    mpctx = worker_process_context()               # fork unless unsafe (old macOS)
    use_fork = n_workers > 1 and mpctx.get_start_method() == "fork"
    ctx = {"pe_axis": pe_axis, "susc_field": susc, "affine": affine,
           "do_rigid": do_rigid, "field_model": field_model}
    _context_fields(ctx)                                  # the field's PE gradient, once
    info = {"iter_updates": [], "n_workers": n_workers, "field_model": field_model}

    # Built once here so that forked workers share them: voxel grid, polynomial basis.
    _voxel_grid((X, Y, Z))
    sh_last = tuple(np.moveaxis(np.empty((X, Y, Z), dtype=bool), pe_axis, -1).shape)
    _poly_basis(sh_last, field_model)
    if field_model == "quadratic":
        _poly_basis_edges(sh_last, field_model)

    d_shape = tuple(int(round(s * (1.0 / _RIGID_DS))) for s in (X, Y, Z))   # scipy zoom's
    blocks = _SharedBlocks()
    sc0_d = None
    spec = None
    timing = info["timing"] = {"init": 0.0, "gp": [], "volumes": []}
    ex = None
    try:
        if n_workers > 1:
            corrected = blocks.new("corrected", series.shape, np.float32)
            pred = blocks.new("pred", (N, X, Y, Z), np.float64)
            if do_rigid:
                sc0_d = blocks.new("sc0_d", (N,) + d_shape, np.float64)
            if not use_fork:
                # spawned workers do not inherit the raw series: share a copy
                blocks.new("series", series.shape, series.dtype)[...] = series
                spec = blocks.spec()
        else:
            corrected = np.empty(series.shape, dtype=np.float32)
            pred = np.zeros((N, X, Y, Z), dtype=np.float64)
            if do_rigid:
                sc0_d = np.empty((N,) + d_shape, dtype=np.float64)
        _POOL.clear()
        _POOL.update(series=series, corrected=corrected, pred=pred, sc0_d=sc0_d)
        t0 = time.time()
        if n_workers > 1:
            ex = ProcessPoolExecutor(max_workers=n_workers, mp_context=mpctx,
                                     initializer=_volume_worker_init, initargs=(ctx, spec))
        # First pass: correct every volume for susceptibility only (no motion, no eddy field).
        # Its downsampled copy is the image that the rigid registration moves in every
        # iteration.
        if ex is not None:
            first_pass = ex.map(_correct_volume_susceptibility_only, range(N), chunksize=1)
            list(_progress(first_pass, N, "Susceptibility", verbose))
        else:
            _set_context(ctx)
            for v in _progress(range(N), N, "Susceptibility", verbose):
                _correct_volume_susceptibility_only(v)
        if mask is None:
            b0 = corrected[..., np.asarray(bvals) < b0_thresh]
            ref = b0.mean(-1) if b0.size else corrected.mean(-1)
            mask = ref > 0.08 * ref.max()
        midx = np.flatnonzero(np.asarray(mask, dtype=bool).reshape(-1))
        timing["init"] = time.time() - t0

        bvecs_rot = bvecs.copy()
        for it in range(n_iter):
            t0 = time.time()
            loo, hyper = _gp_leave_one_out(_masked_signal(corrected, midx), bvals, bvecs)
            for v in range(N):                        # zero outside the mask from the start
                pred[v].reshape(-1)[midx] = loo[v]
            del loo
            t_gp = time.time() - t0
            t1 = time.time()
            round_name = f"Eddy and motion {it + 1}/{n_iter}"
            if ex is not None:
                results = ex.map(_correct_volume_in_worker, range(N), chunksize=1)
                res = list(_progress(results, N, round_name, verbose))
            else:
                # one BLAS thread per volume, as in the workers; the caller's setting is restored
                res = _S._blas_single_thread(
                    lambda volumes=_progress(range(N), N, round_name, verbose):
                    [_correct_volume_in_worker(v) for v in volumes])()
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
                print(f"  eddy iter {it+1}/{n_iter}: GP {t_gp:.1f}s, "
                      f"volumes {time.time()-t1:.1f}s ({n_workers}w), "
                      f"mean|eddy|={upd:.3f}", flush=True)
        if blocks:
            corrected = corrected.copy()              # out of the shared memory
    finally:
        if ex is not None:
            ex.shutdown()
        _POOL.clear()
        _CACHE.clear()
        pred = sc0_d = None                           # let go of the shared memory before freeing it
        blocks.release()
    info["hyper"] = hyper
    return corrected, bvecs_rot, info


def mean_b0_pair(plus_full, minus_full, bvals_plus, bvals_minus):
    """Mean b0 of each arm; a volume is a b0 if its b-value is within 100 of the
    smallest b-value of either arm."""
    bvals_plus, bvals_minus = np.asarray(bvals_plus), np.asarray(bvals_minus)
    thr = float(min(bvals_plus.min(), bvals_minus.min())) + 100.0
    return (np.asarray(plus_full)[..., bvals_plus < thr].mean(-1).astype(np.float64),
            np.asarray(minus_full)[..., bvals_minus < thr].mean(-1).astype(np.float64))


def eddy_correct_pair(plus_full, minus_full, bvals_plus, bvecs_plus, bvals_minus, bvecs_minus,
                      field, pe_axis, voxel_sizes, affine, minus_affine=None,
                      n_iter=2, n_workers=None, verbose=True):
    """Eddy-current and motion correction of both series (``eddy_correct_series`` on each),
    together with the susceptibility correction.

    The PE- series is first moved onto the PE+ grid by ``minus_affine`` (the Stage 0 motion,
    ``info_out["minus_affine"]`` of ``sucor``), so both corrected series are on the PE+ grid.
    ``field`` is the field on the PE+ grid; the PE- series gets ``-field``.
    Returns ``(plus_corrected, minus_corrected, bvecs_lr_rot, bvecs_minus_rot)``.
    """
    import importlib.util
    if importlib.util.find_spec("dipy") is None:
        raise ImportError("the eddy correction registers each volume with DIPY: "
                          "pip install 'sucor[dipy]'")
    voxel_sizes = _S._float_voxel_sizes(voxel_sizes)
    minus_series = minus_full
    if minus_affine is not None:
        A = np.asarray(minus_affine, dtype=np.float64)
        minus_series = np.stack(
            [_S._apply_world_affine(np.asarray(minus_full[..., k], np.float64), A,
                                    plus_full.shape[:3], voxel_sizes)
             for k in range(minus_full.shape[-1])], -1).astype(np.float32)
    kw = {"affine": affine, "n_iter": n_iter, "n_workers": n_workers, "do_rigid": True,
              "verbose": verbose}
    if verbose:
        print(f"PE+ series, {plus_full.shape[-1]} volumes", flush=True)
    plus_ec, rot_plus, _ = eddy_correct_series(
        plus_full, bvals_plus, bvecs_plus, field, pe_axis, voxel_sizes, **kw)
    if verbose:
        print(f"PE- series, {minus_series.shape[-1]} volumes", flush=True)
    minus_ec, rot_minus, _ = eddy_correct_series(
        minus_series, bvals_minus, bvecs_minus, -field, pe_axis, voxel_sizes, **kw)
    return plus_ec, minus_ec, rot_plus, rot_minus
