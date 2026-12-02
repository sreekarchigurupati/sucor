#!/usr/bin/env python3
"""SuCor: susceptibility distortion correction for a pair of EPI images acquired with opposite
phase-encoding (PE) directions.

Stages (numbered as in the paper):
    0. Motion       head motion between the two acquisitions, estimated together
                    with a smooth field
    1. Gain         smooth intensity ratio between the two images
    2. Transport    a first field, line by line along PE, in closed form
                    (optimal transport)
    3. Smoothing    the field is smoothed while its sharp edges are kept
                    (Charbonnier penalty)
    4. Refinement   the field is adjusted until the two corrected images agree,
                    denoised along the way, and kept free of folds
    5. Correction   each image is resampled along PE, keeping the sum of every line

Eddy-current and motion correction of a diffusion series is in sucor_eddy.py.

Usage:
    python sucor.py --plus plus.nii.gz --minus minus.nii.gz
    python sucor.py --plus plus.nii.gz --minus minus.nii.gz --pe-axis 1 --device cuda
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import json
import math
import os
import sys
import time

# torch and some other packages (DIPY, scikit-learn) each ship their own copy of the OpenMP
# threading library. Without this setting, the second copy to load stops the program with
# "OMP: Error #15". On macOS only the first copy can then run threads, so SuCor runs its CPU
# threads on its own pool instead (see ``_thread_context``).
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter


# ============================================================================
# Constants
# ============================================================================

# Stage 4's levels, coarse to fine. Stage 0 runs the first two.
FLUID_SCHEDULE = [
    # (subsamp, fwhm_mm, n_steps, sigma_cross, sigma_pe, max_step)
    (2, 4.0,  60, 3.0, 1.0, 0.4),
    (2, 2.0,  60, 2.0, 0.8, 0.3),
    (1, 1.0, 100, 1.5, 0.5, 0.2),
    (1, 0.0, 120, 1.0, 0.3, 0.15),
]

# Stage 4 smooths each step along PE by at least this much (sigma, in voxels of the level). The
# data say little about field changes from one voxel to the next along PE, so with less
# smoothing the momentum builds up a row-to-row ripple there. Stage 0 uses the schedule's own
# value.
STAGE4_PE_SIGMA_MIN = 1.0

# Momentum of Stage 4's optimiser (the default of sucor(stage4_momentum=...)).
STAGE4_MOMENTUM = 0.95
# Stage 0 always uses this momentum on its two coarse levels: the method was validated with 0.9
# here and 0.95 in Stage 4.
STAGE0_MOMENTUM = 0.9
# Stage 4 ends a level after this many steps without a relative SSD improvement of
# TUNE["s4_tol"] (the default of sucor(stage4_patience=...)).
STAGE4_PATIENCE = 15

# Stage 0 estimates the head motion between the two images together with the field. The motion
# has five parameters: three rotations (radians) about the head's centre and the two shifts
# across PE (mm). A shift along PE is left to the field, which can represent it.
JOINT_LR_ROT = 3e-4                            # Adam step, radians, at the finest level
JOINT_LR_TRANS = 0.05                          # Adam step, mm, at the finest level

# One image is resampled at x + u and the other at x - u. That works without folding only where
# the field changes by less than one voxel per voxel along PE. FOLD_EPS is the safety margin
# kept from that limit.
FOLD_EPS = 0.01

# Spline order used to move the PE- image onto the PE+ grid. That copy is only used to estimate
# the field (the returned PE- image is corrected on its own grid, see sucor()). Cubic keeps it
# nearly as sharp as the PE+ image; trilinear would blur it alone.
ARM_RESAMPLE_ORDER = 3

# Settings of Stages 1-4 that are not arguments of sucor(). Change one by updating the dict in
# place; sucor() rejects keys it does not know.
TUNE = {
    "schedule": None,        # Stage 4 levels in place of FLUID_SCHEDULE
    "s4_sigma": 1.0,         # scale on the fluid smoothing (sigma_cross, sigma_pe) of every level
    "s4_step": 1.0,          # scale on the largest field change per step (max_step)
    "s4_fwhm": 1.0,          # scale on the image smoothing of every level
    "pm_tau": 1.5,           # edge threshold of the field denoise, in units of its noise across PE
    "pm_iters": 4,           # diffusion iterations per denoise
    "s4_tol": 1e-3,          # Stage 4: relative SSD improvement that counts as progress
    "s4_max_scale": 4,       # Stage 4: most steps of a level, as a multiple of the schedule's count
    "gain_fwhm": None,       # Stage 1 smoothing, mm (None: the argument's default, 24)
    "mass_floor_pct": None,  # Stage 2 column mass floor, percentile (None: 1)
    "s3_artur": 5,           # Stage 3 reweighting iterations
}
_TUNE_KEYS = frozenset(TUNE)
_DEFAULT = object()       # keyword default meaning: use the module constant, read at call time


def _reject_unknown_tune_keys():
    """Raise if ``TUNE`` holds a key this module does not use, such as a misspelt one."""
    unknown = sorted(set(TUNE) - _TUNE_KEYS)
    if unknown:
        raise KeyError(f"TUNE has keys this module does not use: {unknown} "
                       f"(known: {sorted(_TUNE_KEYS)})")


# ============================================================================
# Configuration file
# ============================================================================

# Names a settings file may use under [constants], and the module variable each one sets. The
# two BLOCK_* ones only change speed, not the output.
_CONFIG_CONSTANTS = {k: k for k in (
    "FLUID_SCHEDULE", "STAGE4_PE_SIGMA_MIN", "STAGE4_MOMENTUM", "STAGE0_MOMENTUM",
    "STAGE4_PATIENCE", "JOINT_LR_ROT", "JOINT_LR_TRANS", "FOLD_EPS", "ARM_RESAMPLE_ORDER")}
_CONFIG_CONSTANTS.update(BLOCK_LINES="_BLOCK_LINES", BLOCK_WORKERS="_BLOCK_WORKERS")
_CONFIG_INTS = {"STAGE4_PATIENCE", "ARM_RESAMPLE_ORDER", "BLOCK_LINES", "BLOCK_WORKERS",
                "pm_iters", "s3_artur"}


def _config_value(name, value, default):
    """``value`` checked against the kind of ``default`` (a schedule, a number, or None)."""
    if name in ("FLUID_SCHEDULE", "schedule"):
        if value is None and name == "schedule":
            return None
        rows = [tuple(r) for r in value] if isinstance(value, (list, tuple)) else []
        if len(rows) < 2 or any(len(r) != 6 or not all(_is_number(x) for x in r) for r in rows):
            raise ValueError(f"{name} must be at least two rows of (subsamp, fwhm_mm, n_steps, "
                             f"sigma_cross, sigma_pe, max_step), not {value!r}")
        return [(int(r[0]), float(r[1]), int(r[2]), float(r[3]), float(r[4]), float(r[5])) for r in rows]
    if value is None and default is None:
        return None
    if not _is_number(value) or (name in _CONFIG_INTS and int(value) != value):
        raise ValueError(f"{name} must be {'an integer' if name in _CONFIG_INTS else 'a number'}, "
                         f"not {value!r}")
    return int(value) if name in _CONFIG_INTS else value


def _is_number(x):
    """True for an int or a float; False for a bool, which Python also counts as an int."""
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def get_config():
    """The constants in force: ``{"constants": {...}, "tune": {...}}``, in the layout
    ``set_config`` and ``load_config`` take."""
    g = globals()
    return {"constants": {k: g[v] for k, v in _CONFIG_CONSTANTS.items()}, "tune": dict(TUNE)}


def load_config(path):
    """A configuration file as a dict: JSON if the name ends in .json, else TOML."""
    with open(path, "rb") as f:
        if str(path).lower().endswith(".json"):
            return json.load(f)
        import tomllib
        return tomllib.load(f)


def set_config(config):
    """Set this module's constants from ``config`` (a dict, or the path of a TOML or JSON file).

    Sections, all optional: ``constants`` (the names in ``get_config()["constants"]``), ``tune``
    (the keys of ``TUNE``) and ``options`` (command-line options, returned unchanged for
    ``main``). Unknown sections and names raise an error, and nothing is set unless the whole
    file is valid. Later ``sucor()`` calls in this process, and the workers of ``sucor_batch``,
    use the new values. Returns the ``options`` dict."""
    if not isinstance(config, dict):
        config = load_config(config)
    unknown = sorted(set(config) - {"constants", "tune", "options"})
    if unknown:
        raise KeyError(f"unknown config sections {unknown} (known: constants, tune, options)")
    g, new = globals(), {}
    for sec, known in (("constants", _CONFIG_CONSTANTS), ("tune", _TUNE_KEYS)):
        vals = config.get(sec, {})
        unknown = sorted(set(vals) - set(known))
        if unknown:
            raise KeyError(f"unknown [{sec}] names {unknown} (known: {sorted(known)})")
        new[sec] = {k: _config_value(k, v, g[known[k]] if sec == "constants" else TUNE[k])
                    for k, v in vals.items()}
    for k, v in new["constants"].items():
        g[_CONFIG_CONSTANTS[k]] = v
    TUNE.update(new["tune"])
    return dict(config.get("options", {}))


# ============================================================================
# Threads, devices, memory
# ============================================================================

def _blas_single_thread(fn):
    """Run ``fn`` with the BLAS libraries in the process (OpenBLAS, MKL, ...) limited to one
    thread, and restore them afterwards.

    Used for Stages 3 and 4. Their BLAS calls are tiny, but each one wakes the BLAS thread pool,
    whose threads then keep busy the cores that SuCor's own threads need: with 8 BLAS threads
    next to 8 SuCor threads, a stage ran 12 times slower on 8 cores. The results do not depend
    on the BLAS thread count. Does nothing if threadpoolctl is not installed."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            from threadpoolctl import threadpool_limits
        except ImportError:
            return fn(*args, **kwargs)
        with threadpool_limits(limits=1, user_api="blas"):
            return fn(*args, **kwargs)
    return wrapper


def resolve_device(device="auto"):
    """``device`` as a torch.device; "auto" (or None): CUDA, else Apple MPS, else CPU."""
    if device is None or str(device) == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def _float64_device(device):
    """Where float64 work goes: ``device`` itself, or the CPU when it has no float64 (MPS)."""
    dev = resolve_device(device)
    return torch.device("cpu") if dev.type == "mps" else dev


_POOLS = {}
_THREADS = [None]                                  # the thread count of the SuCor call in progress


def _num_threads():
    """SuCor's thread count: that of the call in progress (``_thread_context``), else 1."""
    return _THREADS[0] or 1


def _pool():
    """A thread pool with SuCor's thread count, kept for reuse."""
    from concurrent.futures import ThreadPoolExecutor
    n = _num_threads()
    key = (os.getpid(), n)                         # a forked worker process gets its own pool
    if key not in _POOLS:
        _POOLS[key] = ThreadPoolExecutor(max_workers=n, thread_name_prefix="sucor")
    return _POOLS[key], n


def _slab_boundaries(m, k):
    """Boundaries of ``k`` nearly equal consecutive parts of ``range(m)``."""
    return [int(round(i * m / k)) for i in range(k + 1)]


def _run_on_slabs(job, n):
    """Run ``job(slice)`` over consecutive slices that cover ``range(n)``, one per thread,
    on the thread pool."""
    pool, nt = _pool()
    if nt == 1 or n < 2 * nt:
        job(slice(0, n))
        return
    cuts = _slab_boundaries(n, nt)
    list(pool.map(job, map(slice, cuts[:-1], cuts[1:])))


def _available_memory_gb():
    """Return approximate available memory in GB across platforms."""
    try:
        import psutil
        return psutil.virtual_memory().available / (1024 ** 3)
    except Exception:
        pass
    if sys.platform == "darwin":
        try:
            import subprocess
            out = subprocess.check_output(["vm_stat"], text=True)
            page_bytes = 16384
            free_like = 0
            for ln in out.splitlines():
                low = ln.lower()
                if (low.startswith("pages free")
                    or low.startswith("pages inactive")
                    or low.startswith("pages speculative")
                    or low.startswith("pages purgeable")):
                    free_like += int(ln.split(":")[1].strip().rstrip("."))
            return free_like * page_bytes / (1024 ** 3)
        except Exception:
            pass
    if os.name == "nt":
        try:
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                    (k, ctypes.c_ulonglong) for k in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile",
                                                      "ullAvailPageFile", "ullTotalVirtual",
                                                      "ullAvailVirtual", "ullAvailExtendedVirtual")]
            st = _MemStatus()
            st.dwLength = ctypes.sizeof(st)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return st.ullAvailPhys / (1024 ** 3)
        except Exception:
            pass
    try:
        with open("/proc/meminfo") as f:
            for ln in f:
                if ln.startswith("MemAvailable:"):
                    return int(ln.split()[1]) * 1024 / (1024 ** 3)
    except Exception:
        pass
    return 4.0


def _cgroup_cpu_quota():
    """CPU limit set on a container (for example `docker run --cpus=4`), rounded up, or None if
    there is none. Such a limit does not show in the affinity mask, which still lists every
    core."""
    try:                                                  # cgroup v2: "max 100000" / "400000 100000"
        with open("/sys/fs/cgroup/cpu.max") as f:
            quota, period = f.read().split()[:2]
        if quota != "max":
            return max(1, math.ceil(int(quota) / int(period)))
        return None
    except (OSError, ValueError):
        pass
    try:                                                  # cgroup v1
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as f:
            quota = int(f.read())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as f:
            period = int(f.read())
        if quota > 0 and period > 0:
            return max(1, math.ceil(quota / period))
    except (OSError, ValueError):
        pass
    return None


def available_cpus():
    """CPUs this process is allowed to use.

    os.cpu_count() gives the machine's total, which is wrong when the process is restricted: a
    4-CPU SLURM job on a 128-core node still sees 128. This follows the affinity mask (SLURM,
    taskset, docker --cpuset-cpus) and a container CPU limit (docker --cpus), and uses the total
    elsewhere (macOS, Windows). SLURM_CPUS_PER_TASK also limits the result, for clusters that do
    not bind jobs to cores."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    quota = _cgroup_cpu_quota()
    n = min(n, quota) if quota else n
    with contextlib.suppress(KeyError, ValueError):
        n = min(n, int(os.environ["SLURM_CPUS_PER_TASK"]))
    return max(1, n)


def _requested_cpus():
    """The CPU count the user asked for (--n-cpus, which sets SUCOR_N_CPUS), or None."""
    val = os.environ.get("SUCOR_N_CPUS", "").strip()
    if not val:
        return None
    if int(val) < 1:
        raise ValueError(f"SUCOR_N_CPUS must be a positive integer, got {val!r}")
    return int(val)


def cpu_budget():
    """Number of CPUs SuCor's worker pools use: the explicit request if given, else
    everything available to this process."""
    return _requested_cpus() or available_cpus()


_THREADS_SET = {}
_TORCH_THREADS_AT_IMPORT = torch.get_num_threads()     # torch's own choice (or OMP_NUM_THREADS)


def configure_threads(n=None):
    """Set the number of CPU threads SuCor uses (``n``) and return the number in force.

    Without ``n`` the count is, in this order: SUCOR_N_CPUS if set; the caller's own
    ``torch.set_num_threads`` if there was one; else the CPUs this process may use
    (``cpu_budget()``), limited to torch's default, because hyperthreads and efficiency cores do
    not speed this work up.

    The output does not depend on ``n``: the CPU result is bit-identical for any thread count.
    The threads are SuCor's own (see ``_thread_context``); torch's thread count is left as the
    caller set it."""
    if n is not None:
        _THREADS_SET["requested"] = int(n)
    n = _THREADS_SET.get("requested") or _requested_cpus()
    if not n:
        cur = torch.get_num_threads()
        # torch's count differs from its own default, so the caller set it: use that
        n = cur if cur != _TORCH_THREADS_AT_IMPORT else min(cpu_budget(), _TORCH_THREADS_AT_IMPORT)
    return max(1, int(n))


@contextlib.contextmanager
def _thread_context():
    """Context of a SuCor call: sets its thread count (``configure_threads``) and turns torch's own
    threading off; both are restored on exit.

    The work runs on SuCor's own thread pool (``_pool``): every CPU stage is cut into slabs or
    blocks of lines, and each thread works through one with torch, NumPy and SciPy calls.
    torch's OpenMP threads are never started. This matters on macOS when another package has
    loaded its own copy of the OpenMP library (the DIPY and scikit-learn wheels include one):
    threads started by the copy loaded second crash or hang. The results do not depend on the
    thread count. A call made inside another keeps the outer call's settings."""
    if _THREADS[0] is not None:
        yield
        return
    old = torch.get_num_threads()
    _THREADS[0] = configure_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        _THREADS[0] = None
        torch.set_num_threads(old)


def _with_thread_context(fn):
    """Run ``fn`` inside ``_thread_context``."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _thread_context():
            return fn(*args, **kwargs)
    return wrapper


# ============================================================================
# Sum-conserving resampling of PE lines (used by Stages 2 and 5)
# ============================================================================

def _cdf_batch(rho):
    """CDF from density.  rho: (N, n) -> cdf: (N, n+1)."""
    N, n = rho.shape
    cdf = np.zeros((N, n + 1), dtype=np.float64)
    np.cumsum(np.clip(rho, 0.0, None), axis=1, out=cdf[:, 1:])
    return cdf


def _row_offsets(cdf_last):
    """Offsets that make the rows' CDFs one increasing sequence (``_inverse_cdf_batch``)."""
    offsets = np.zeros(len(cdf_last), dtype=np.float64)
    if len(cdf_last) > 1:
        offsets[1:] = np.cumsum(cdf_last[:-1] + 1.0)
    return offsets


def _inverse_cdf_batch(cdf, masses, edges, eps, offsets):
    """Inverse of each row's CDF, for all rows in one search. ``offsets``: the rows'
    ``_row_offsets``. When the rows are a block of a larger batch, pass the whole batch's
    offsets: the last digits of the result depend on them."""
    N, n_plus_1 = cdf.shape
    m = masses.shape[1]

    masses = np.clip(masses, cdf[:, :1], cdf[:, -1:])

    cdf_flat = (cdf + offsets[:, None]).ravel()
    masses_flat = (masses + offsets[:, None]).ravel()

    idx_r_flat = np.searchsorted(cdf_flat, masses_flat, side="right")
    row_starts = (np.arange(N) * n_plus_1)[:, None]
    idx_r = np.clip(idx_r_flat.reshape(N, m) - row_starts, 1, n_plus_1 - 1)
    idx_l = idx_r - 1

    rows = np.arange(N)[:, None]
    m_l = cdf[rows, idx_l]
    m_r = cdf[rows, idx_r]
    w = (masses - m_l) / np.maximum(m_r - m_l, eps)
    return edges[idx_l] + w * (edges[idx_r] - edges[idx_l])


def _pushforward_batch(rho, mapped_edges, eps=1e-12):
    """Fold-aware pushforward.  rho: (N, n), mapped_edges: (N, n+1)."""
    N, n = rho.shape
    out = np.zeros((N, n), dtype=np.float64)

    mapped_edges = np.clip(mapped_edges, -0.5, n - 0.5)

    mass = np.maximum(rho, 0.0)
    left = mapped_edges[:, :-1]
    right = mapped_edges[:, 1:]
    lo = np.minimum(left, right)
    hi = np.maximum(left, right)
    width = hi - lo
    narrow = width <= eps
    width_safe = np.where(narrow, 1.0, width)
    nearest_k = np.floor(lo + 0.5).astype(np.intp)

    source_edges = np.arange(n + 1, dtype=np.float64) - 0.5
    max_spread = min(
        int(np.ceil(np.max(np.abs(mapped_edges - source_edges[None, :])))) + 2,
        n,
    )
    # Every source voxel j spreads its mass over the destination voxels j + dk it overlaps.
    for dk in range(-max_spread, max_spread + 1):
        j0, j1 = max(0, -dk), min(n, n - dk)       # the source voxels with j + dk on the grid
        if j1 <= j0:
            continue
        src = slice(j0, j1)
        k_sel = np.arange(j0 + dk, j1 + dk)
        bin_lo = k_sel - 0.5
        bin_hi = k_sel + 0.5

        overlap = np.maximum(
            0.0,
            np.minimum(hi[:, src], bin_hi[None, :])
            - np.maximum(lo[:, src], bin_lo[None, :]),
        )
        wide_contrib = mass[:, src] * overlap / width_safe[:, src]
        # a voxel squeezed to zero width puts all its mass into the voxel it lands in
        narrow_match = nearest_k[:, src] == k_sel[None, :]
        narrow_contrib = np.where(
            narrow[:, src] & narrow_match, mass[:, src], 0.0
        )
        out[:, j0 + dk:j1 + dk] += np.where(narrow[:, src], narrow_contrib, wide_contrib)

    return out


def _linear_weights(mapped_edges, n):
    """Where each mapped edge falls on the voxel grid: (index of the voxel edge on its left, index
    of the one on its right, weight of the right one). This depends only on the field, so Stage
    5 computes it once per image and uses it for every volume."""
    orig_edges = np.arange(n + 1, dtype=np.float64) - 0.5
    me = np.clip(mapped_edges, orig_edges[0], orig_edges[-1])

    idx_r = np.searchsorted(orig_edges, me.ravel(), side="right").reshape(me.shape)
    idx_r = np.clip(idx_r, 1, n)
    idx_l = idx_r - 1
    w = (me - orig_edges[idx_l]) / np.maximum(
        orig_edges[idx_r] - orig_edges[idx_l], 1e-12
    )
    return idx_l, idx_r, w


def _pullback_batch(rho, mapped_edges, weights=None):
    """Resample each line at its mapped voxel edges, keeping the line's sum: each output voxel is
    the difference of the line's CDF between its two mapped edges. rho: (N, n), mapped_edges:
    (N, n+1). ``weights``: ``_linear_weights(mapped_edges, n)`` if already computed."""
    N, n = rho.shape
    cdf = _cdf_batch(rho)
    idx_l, idx_r, w = _linear_weights(mapped_edges, n) if weights is None else weights
    rows = np.arange(N)[:, None]
    c_l = cdf[rows, idx_l]
    c_r = cdf[rows, idx_r]
    cdf_mapped = c_l + w * (c_r - c_l)
    return np.abs(np.diff(cdf_mapped, axis=1))


def _cubic_weights(mapped_edges, n):
    """``_linear_weights`` for ``_pullback_batch_cubic``: (index of the voxel that holds
    each mapped edge, the four cubic Hermite basis values at its position in the voxel)."""
    me = np.clip(mapped_edges, -0.5, n - 0.5)
    i = np.clip(np.floor(me + 0.5).astype(np.intp), 0, n - 1)
    t = me - (i - 0.5)
    t2 = t * t
    t3 = t2 * t
    return i, 2 * t3 - 3 * t2 + 1, t3 - 2 * t2 + t, -2 * t3 + 3 * t2, t3 - t2


def _pullback_batch_cubic(rho, mapped_edges, weights=None):
    """``_pullback_batch`` with a smoother (cubic) interpolation of the CDF.

    ``_pullback_batch`` interpolates the CDF linearly between voxel edges, which treats the
    signal as constant within a voxel. For a shift of a fraction of a voxel that is linear
    interpolation of the image, and it blurs: about a third of the signal power is lost at a
    quarter of the sampling frequency. Here the CDF is a cubic Hermite spline. Its slope at each
    voxel edge is the harmonic mean of the two neighbouring voxels (Fritsch & Carlson), and zero
    next to an empty voxel. The CDF still never decreases, so the output is non-negative, and
    the sum of each line is kept exactly.
    rho: (N, n), mapped_edges: (N, n+1). ``weights``: ``_cubic_weights(mapped_edges, n)`` if
    already computed."""
    N, n = rho.shape
    r = np.clip(rho, 0.0, None)
    cdf = np.zeros((N, n + 1), dtype=np.float64)
    np.cumsum(r, axis=1, out=cdf[:, 1:])
    m = np.zeros((N, n + 1), dtype=np.float64)
    a, b = r[:, :-1], r[:, 1:]
    m[:, 1:-1] = np.where((a > 0) & (b > 0), 2.0 * a * b / np.maximum(a + b, 1e-300), 0.0)
    m[:, 0] = r[:, 0]
    m[:, -1] = r[:, -1]
    i, h00, h10, h01, h11 = _cubic_weights(mapped_edges, n) if weights is None else weights
    rows = np.arange(N)[:, None]
    cm = (h00 * cdf[rows, i] + h10 * m[rows, i]
          + h01 * cdf[rows, i + 1] + h11 * m[rows, i + 1])
    return np.abs(np.diff(cm, axis=1))


def _edges_from_field(field_lines, n):
    """Voxel-centre displacements -> voxel-edge displacements."""
    u = np.empty((field_lines.shape[0], n + 1), dtype=np.float64)
    u[:, 1:-1] = 0.5 * (field_lines[:, :-1] + field_lines[:, 1:])
    if n > 2:                                  # FOV ends: the interior edge next to them (see _FluidSSD._edges_field)
        u[:, 0] = u[:, 1]
        u[:, -1] = u[:, -2]
    else:
        u[:, 0] = field_lines[:, 0]
        u[:, -1] = field_lines[:, -1]
    return u


# ============================================================================
# Stage 2: column-wise optimal transport
# ============================================================================

@_with_thread_context
def compute_column_ot(a_lines, b_lines, n, edges, eps=1e-8,
                      mass_floor_pct=1.0):
    """Stage 2: a first field for every PE line, by 1-D optimal transport.

    Each PE line of the two images is treated as a 1-D density. The line's field is the
    displacement that brings both onto the density halfway between them, and it has a closed
    form. Lines whose sum is below the ``mass_floor_pct`` percentile (background) get no
    estimate.

    Returns (field_lines (N, n), line_conf (N,), valid (N,)).
    """
    if TUNE["mass_floor_pct"] is not None:
        mass_floor_pct = TUNE["mass_floor_pct"]
    N = a_lines.shape[0]
    ma = np.sum(a_lines, axis=1)
    mb = np.sum(b_lines, axis=1)
    m_max = np.maximum(ma, mb)

    nonzero = m_max[m_max > eps]
    floor = float(np.percentile(nonzero, mass_floor_pct)) if nonzero.size > 0 else eps
    valid = m_max > floor

    line_conf = np.zeros(N, dtype=np.float64)
    field0 = np.zeros((N, n), dtype=np.float64)

    idx_v = np.where(valid)[0]
    if len(idx_v) == 0:
        return field0, line_conf, valid

    ma_v, mb_v = ma[idx_v], mb[idx_v]
    line_conf[idx_v] = np.minimum(ma_v, mb_v) / np.maximum(
        np.maximum(ma_v, mb_v), eps
    )
    mbar = 0.5 * (ma_v + mb_v)
    field0[idx_v] = _column_ot_blocks(a_lines, b_lines, idx_v, ma_v, mb_v, mbar,
                                      line_conf, edges, eps)
    return field0, line_conf, valid


def _column_ot_blocks(a_lines, b_lines, idx_v, ma_v, mb_v, mbar, line_conf, edges, eps):
    """The valid lines' field, computed on blocks of lines in threads. Every operation is
    per line except the row offsets of ``_inverse_cdf_batch``, which are computed for the
    whole batch first, so the result does not depend on the blocks."""
    pool, nt = _pool()
    nv = len(idx_v)
    nb = max(nt, -(-nv // 1024))
    cuts = _slab_boundaries(nv, nb)
    blocks = [slice(cuts[i], cuts[i + 1]) for i in range(nb) if cuts[i + 1] > cuts[i]]

    def cdfs(sl):
        # both arms scaled to the line's mean mass, and their CDFs
        ra = a_lines[idx_v[sl]] * (mbar[sl] / np.maximum(ma_v[sl], eps))[:, None]
        rb = b_lines[idx_v[sl]] * (mbar[sl] / np.maximum(mb_v[sl], eps))[:, None]
        return ra, rb, _cdf_batch(ra), _cdf_batch(rb)
    first = list(pool.map(cdfs, blocks))
    off_a = _row_offsets(np.concatenate([f[2][:, -1] for f in first]))
    off_b = _row_offsets(np.concatenate([f[3][:, -1] for f in first]))

    def rest(k):
        sl = blocks[k]
        ra, rb, fa, fb = first[k]
        oa, ob = off_a[sl], off_b[sl]
        # transport maps between the arms, and the density halfway along them
        t_ab = _inverse_cdf_batch(fb, fa, edges, eps, ob)
        t_ba = _inverse_cdf_batch(fa, fb, edges, eps, oa)
        edges_row = edges[None, :]
        rho_mid = 0.5 * (
            _pushforward_batch(ra, 0.5 * (edges_row + t_ab), eps)
            + _pushforward_batch(rb, 0.5 * (edges_row + t_ba), eps)
        )
        mmid = np.sum(rho_mid, axis=1)
        renorm = mmid > eps
        rho_mid[renorm] *= (mbar[sl][renorm] / mmid[renorm])[:, None]
        # the field: half the difference of the maps from the midpoint to each arm
        fm = _cdf_batch(rho_mid)
        s_to_a = _inverse_cdf_batch(fa, fm, edges, eps, oa)
        s_to_b = _inverse_cdf_batch(fb, fm, edges, eps, ob)
        u_edges = 0.5 * (s_to_a - s_to_b)
        u_centers = 0.5 * (u_edges[:, :-1] + u_edges[:, 1:])
        u_centers *= line_conf[idx_v[sl], None]
        return u_centers
    return np.concatenate(list(pool.map(rest, range(len(blocks)))), axis=0)


# ============================================================================
# Stage 3: Charbonnier regularisation (FFT-preconditioned half-quadratic IRLS)
# ============================================================================
# Sums are the only operations whose result could change with the number of threads. They go
# through _torch_sum, which always adds the numbers in the same order. Medians are exact.

def _cross_pe_grad_std(u, ndim):
    """Noise level of the field's differences across PE (every axis but the last), from their
    median absolute deviation."""
    all_g = [np.diff(u, axis=ax).ravel() for ax in range(ndim - 1)]
    gc = np.concatenate(all_g)
    nz = gc[gc != 0]
    if len(nz) < 10:
        return 0.0
    return float(np.median(np.abs(nz - np.median(nz))) / 0.6745)


def _noise_from_mad(vals):
    """Noise level of a field from its differences ``vals``: their median absolute deviation
    as a standard deviation, divided by sqrt(2) because a difference holds the noise of two
    voxels. None with fewer than 10 values."""
    if len(vals) < 10:
        return None
    mad = np.median(np.abs(vals - np.median(vals))) / 0.6745
    return max(float(mad / np.sqrt(2.0)), 1e-3)


def _estimate_field_noise(field0, valid_mask=None):
    """Noise level of the field along each axis, from the median absolute deviation of its
    differences (an axis with too few differences uses all axes together)."""
    ndim = field0.ndim
    fallback = max(float(np.std(field0[field0 != 0])) * 0.1
                   if np.any(field0 != 0) else 0.1, 1e-3)
    all_diffs = []
    per_axis = []
    for ax in range(ndim):
        d = np.diff(field0, axis=ax)
        if valid_mask is not None:
            sl = [slice(None)] * ndim
            sl[ax] = slice(1, None)
            vm = valid_mask[tuple(sl)]
            vals = d[vm]
        else:
            vals = d[d != 0]
        s = _noise_from_mad(vals)
        per_axis.append(s)
        if s is not None:
            all_diffs.append(vals)
    if not all_diffs:
        return [fallback] * ndim
    overall = _noise_from_mad(np.concatenate(all_diffs)) or fallback
    return [s if s is not None else overall for s in per_axis]


_TSUM_ROW = 4096


def _as_float64_tensor(a, dev):
    """``a`` as a contiguous float64 tensor on the device ``dev``."""
    return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64, device=dev)


def _torch_sum(x, row=None):
    """Sum of a float64 tensor that does not depend on the number of threads: each row of ``row``
    elements (default: the last dimension) is summed by one thread in a fixed order, and then
    the row sums are summed."""
    if row is None:
        row = x.shape[-1] if x.dim() > 1 else _TSUM_ROW
    x = x.reshape(-1)
    n = x.numel()
    if n % row:
        pad = (-n) % row
        x = torch.cat([x, x.new_zeros(pad)])
    return x.view(-1, row).sum(dim=1).sum()


def _torch_mean(x):
    """Mean of a float64 tensor that does not depend on the number of threads (``_torch_sum``)."""
    return _torch_sum(x) / x.numel()


def _torch_median(x):
    """np.median: the middle value, or the mean of the two middle values."""
    x = x.reshape(-1)
    n = x.numel()
    hi = torch.kthvalue(x, n // 2 + 1).values
    if n % 2:
        return hi
    lo = torch.kthvalue(x, n // 2).values
    return (lo + hi) / 2.0


def _torch_diff(u, ax):
    """Differences between neighbouring elements of ``u`` along the axis ``ax``."""
    n = u.shape[ax]
    return u.narrow(ax, 1, n - 1) - u.narrow(ax, 0, n - 1)


def _diagonal_difference_views(u, ax0, ax1, direction):
    """(dst, src) views of a diagonal difference in the (ax0, ax1) plane:
    u[i+1, j+1] - u[i, j] (direction +1) or u[i+1, j] - u[i, j+1] (direction -1)."""
    n0, n1 = u.shape[ax0], u.shape[ax1]
    hi, lo = u.narrow(ax0, 1, n0 - 1), u.narrow(ax0, 0, n0 - 1)
    if direction == 1:
        return hi.narrow(ax1, 1, n1 - 1), lo.narrow(ax1, 0, n1 - 1)
    return hi.narrow(ax1, 0, n1 - 1), lo.narrow(ax1, 1, n1 - 1)


def _apply_reweighted_operator(u, w_data, w_axis, w_diag, shape):
    """The linear operator of one reweighting step: B_data + Σ λ_i D_i^T W_i D_i + 0.5 Σ λ_j D_dj^T
    W_dj D_dj (differences along the axes and along the diagonals). ``w_axis`` holds (lam * w,
    ax) and ``w_diag`` (0.5 * lam / 2 * w, ax0, ax1, direction), scaled once per step.

    On the CPU it runs on slabs of the first axis on the thread pool. Each slab is computed with
    one extra plane on each side, so every voxel in it gets all of its terms, in the same order."""
    u = u.reshape(shape)
    n0 = shape[0]
    if u.device.type != "cpu" or len(shape) < 2:
        return _reweighted_operator(u, w_data, w_axis, w_diag).reshape(-1)
    out = torch.empty_like(u)

    def job(sl):
        lo, hi = max(sl.start - 1, 0), min(sl.stop + 1, n0)

        def part(w, ax):                           # the weights of the differences inside [lo, hi)
            return w[lo:hi - 1] if ax == 0 else w[lo:hi]
        o = _reweighted_operator(u[lo:hi], w_data[lo:hi], [(part(lw, ax), ax) for lw, ax in w_axis],
                      [(part(lw, ax0), ax0, ax1, d) for lw, ax0, ax1, d in w_diag])
        out[sl] = o[sl.start - lo:sl.stop - lo]
    _run_on_slabs(job, n0)
    return out.reshape(-1)


def _reweighted_operator(u, w_data, w_axis, w_diag):
    """``_apply_reweighted_operator`` on one array, without the slabs."""
    shape = u.shape
    out = w_data * u
    for lw, ax in w_axis:
        n = shape[ax]
        g = lw * _torch_diff(u, ax)
        out.narrow(ax, 0, n - 1).sub_(g)
        out.narrow(ax, 1, n - 1).add_(g)
    for lw, ax0, ax1, direction in w_diag:
        dst, src = _diagonal_difference_views(u, ax0, ax1, direction)
        g = lw * (dst - src)
        odst, osrc = _diagonal_difference_views(out, ax0, ax1, direction)
        odst.add_(g)
        osrc.sub_(g)
    return out


def _slab_map(fn, u, axes):
    """``fn(u)`` for an elementwise ``fn`` of differences of ``u`` along ``axes``, computed
    on slabs of another axis on the thread pool."""
    free = [d for d in range(u.ndim) if d not in axes]
    if u.device.type != "cpu" or not free:
        return fn(u)
    ax = max(free, key=u.shape.__getitem__)
    shape = list(u.shape)
    for d in axes:
        shape[d] -= 1
    out = torch.empty(shape, dtype=u.dtype)

    def job(sl):
        out.narrow(ax, sl.start, sl.stop - sl.start).copy_(fn(u.narrow(ax, sl.start, sl.stop - sl.start)))
    _run_on_slabs(job, u.shape[ax])
    return out


def _torch_cross_pe_grad_std(u, ndim):
    """``_cross_pe_grad_std`` on a torch tensor."""
    gc = torch.cat([_torch_diff(u, ax).reshape(-1) for ax in range(ndim - 1)])
    nz = gc[gc != 0]
    if nz.numel() < 10:
        return 0.0
    med = _torch_median(nz)
    return float(_torch_median(torch.abs(nz - med)) / 0.6745)


def _mean_weight_fourier_symbol(shape, lam_perp, lam_pe, w_axis_means, w_diag_means, ndim,
                           dev):
    """The operator in Fourier space when every weight is replaced by its mean. It is the
    preconditioner of the conjugate gradients and, with all weights 1, the quadratic problem of
    ``_morozov_smoothing_strength``."""
    K = torch.ones(shape, dtype=torch.float64, device=dev)
    pe_ax = ndim - 1
    for ax in range(ndim):
        lam = lam_pe if ax == pe_ax else lam_perp
        k = np.fft.fftfreq(shape[ax]) * 2.0 * np.pi
        sym1d = 2.0 * (1.0 - np.cos(k))
        slc = [1] * ndim
        slc[ax] = shape[ax]
        K = K + (lam * w_axis_means[ax]) * _as_float64_tensor(sym1d, dev).reshape(slc)
    pair_idx = 0
    for i in range(ndim):
        for j in range(i + 1, ndim):
            lam_i = lam_pe if i == pe_ax else lam_perp
            lam_j = lam_pe if j == pe_ax else lam_perp
            lam_ij = np.sqrt(lam_i * lam_j)
            k_i = np.fft.fftfreq(shape[i]) * 2.0 * np.pi
            k_j = np.fft.fftfreq(shape[j]) * 2.0 * np.pi
            w_plus, w_minus = w_diag_means[pair_idx]
            term = 0.5 * lam_ij * (w_plus * (1.0 - np.cos(k_i[:, None] + k_j[None, :]))
                                   + w_minus * (1.0 - np.cos(k_i[:, None] - k_j[None, :])))
            slc = [1] * ndim
            slc[i], slc[j] = shape[i], shape[j]
            K = K + _as_float64_tensor(term, dev).reshape(slc)
            pair_idx += 1
    return K


def _torch_rfft(x, workers):
    """Real FFT over all axes: torch on CUDA, SciPy with ``workers`` threads on the CPU."""
    if x.is_cuda:
        return torch.fft.rfftn(x)
    import scipy.fft as _sfft                         # multithreaded pocketfft on CPU
    return torch.from_numpy(_sfft.rfftn(x.numpy(), workers=workers))


def _torch_irfft(X, shape, workers):
    """Inverse of ``_torch_rfft``, back to an array of ``shape``."""
    if X.is_cuda:
        return torch.fft.irfftn(X, s=shape)
    import scipy.fft as _sfft
    return torch.from_numpy(_sfft.irfftn(X.numpy(), s=shape, workers=workers))


def _rfft_half(K):
    """The rfft half of a real, even Fourier symbol."""
    return K[..., : K.shape[-1] // 2 + 1].contiguous()


def _morozov_smoothing_strength(field0_t, valid_t, sigma_pe_target, pe_ratio, ndim, dev,
                         n_iter=20, tol=0.05):
    """Strength of the smoothing (lambda), chosen so that the noise of the smoothed field across PE
    matches ``sigma_pe_target`` (the discrepancy principle). Found by bisection on a quadratic
    version of the problem, which has a closed form in Fourier space."""
    shape = tuple(field0_t.shape)
    nw = _num_threads()
    f_hat = _torch_rfft(field0_t * valid_t, nw)

    def solve(lam_perp):
        lam_pe = lam_perp * pe_ratio
        K = _mean_weight_fourier_symbol(shape, lam_perp, lam_pe, [1.0] * ndim,
                                   [(1.0, 1.0)] * (ndim * (ndim - 1) // 2), ndim, dev)
        return _torch_irfft(f_hat / torch.clamp(_rfft_half(K), min=1e-12), shape, nw)

    lo, hi = 1e-3, 1e4
    best_lam = 1.0
    for _ in range(n_iter):
        mid = float(np.sqrt(lo * hi))
        gn = _torch_cross_pe_grad_std(solve(mid), ndim)
        if abs(gn - sigma_pe_target) / max(sigma_pe_target, 1e-12) < tol:
            return mid
        if gn > sigma_pe_target:
            lo = mid
        else:
            hi = mid
        best_lam = mid
    return best_lam


def _torch_conjugate_gradient(matvec, psolve, b, x0, rtol, maxiter, row=None):
    """scipy.sparse.linalg.cg (SciPy 1.17), step for step, on torch vectors."""
    def dot(a, c):
        return _torch_sum(a * c, row)

    x = x0.clone()
    bnrm2 = float(torch.sqrt(dot(b, b)))
    atol = rtol * bnrm2
    if bnrm2 == 0:
        return b.clone()
    r = b - matvec(x) if bool(torch.any(x != 0)) else b.clone()
    rho_prev, p = None, None
    for it in range(maxiter):
        if float(torch.sqrt(dot(r, r))) < atol:
            return x
        z = psolve(r)
        rho_cur = dot(r, z)
        p = p * (rho_cur / rho_prev) + z if it > 0 else z.clone()
        q = matvec(p)
        alpha = rho_cur / dot(p, q)
        x = x + alpha * p
        r = r - alpha * q
        rho_prev = rho_cur
    return x


@_with_thread_context
@_blas_single_thread
def fast_charbonnier(field0, valid_field, init_field=None, tau=1.5,
                     n_artur=3, cg_maxiter=15, cg_tol=1e-4, verbose=False, device="cpu"):
    """Stage 3: smooth the field while keeping its sharp edges (PE is the last axis).

    Minimises a Charbonnier penalty on the field's differences by iteratively reweighted least
    squares. Three things keep it fast:
      1. The smoothing strength is found once, on a quadratic version of the problem that has a
           closed form in Fourier space (``_morozov_smoothing_strength``), not by repeating the
           whole solve.
      2. Each reweighting step is solved by conjugate gradients with a Fourier preconditioner,
           which converges in 3-5 iterations.
      3. ``init_field`` can give a starting point. The penalty is convex, so the result is the
           same from any start; a good one only saves iterations.

    Runs in float64 on torch tensors (on the CPU with SuCor's threads, or ``device="cuda"``). On
    the CPU the result does not depend on the thread count.
    """
    dev = torch.device(device)
    shape = field0.shape
    ndim = field0.ndim
    pe_ax = ndim - 1
    valid_np = (valid_field.astype(np.float64) if valid_field is not None
                else np.ones_like(field0))

    # The field's noise level, estimated once.
    per_axis = _estimate_field_noise(field0, valid_field)
    sigma_pe = per_axis[-1]
    sigma_cross = float(np.mean(per_axis[:-1]))
    delta = tau * sigma_cross
    # A susceptibility field is smooth along PE, so its changes along PE count as noise and are
    # penalised more than those across PE.
    pe_ratio = (sigma_pe / max(sigma_cross, 1e-8)) ** 2

    f0 = _as_float64_tensor(field0, dev)
    valid_f = _as_float64_tensor(valid_np, dev)
    # Charbonnier weight of a difference t: 1 / (delta * sqrt(delta^2 + t^2))
    def weight_fn(t):
        return 1.0 / (delta * torch.sqrt(delta * delta + t * t))

    lam_perp = _morozov_smoothing_strength(f0, valid_f, sigma_pe, pe_ratio, ndim, dev)
    lam_pe = lam_perp * pe_ratio
    if verbose:
        print(f"  charbonnier: lam_perp={lam_perp:.3e} "
              f"lam_pe={lam_pe:.3e} delta={delta:.3f}")

    diag_pairs = [(i, j, d) for i in range(ndim) for j in range(i + 1, ndim)
                  for d in (+1, -1)]
    _SQRT2 = float(np.sqrt(2.0))

    def lam_axis(ax): return lam_pe if ax == pe_ax else lam_perp
    def lam_diag(a0, a1): return np.sqrt(lam_axis(a0) * lam_axis(a1))

    u = _as_float64_tensor(init_field if init_field is not None else field0, dev).clone()
    rhs = (valid_f * f0).reshape(-1)

    for it in range(n_artur):
        w_axis_list, w_axis_means = [], []
        for ax in range(ndim):
            w = _slab_map(lambda v, ax=ax: weight_fn(_torch_diff(v, ax)), u, (ax,))
            w_axis_list.append((_slab_map(lambda v, ax=ax: lam_axis(ax) * v, w, ()), ax))
            w_axis_means.append(float(_torch_mean(w)))

        w_diag_list, means = [], []
        for ax0, ax1, direction in diag_pairs:

            def diag_weight(v, ax0=ax0, ax1=ax1, direction=direction):
                dst, src = _diagonal_difference_views(v, ax0, ax1, direction)
                return weight_fn((dst - src) / _SQRT2)   # a diagonal step is sqrt(2) voxels long
            w = _slab_map(diag_weight, u, (ax0, ax1))
            lam = lam_diag(ax0, ax1)
            w_diag_list.append((_slab_map(lambda v, lam=lam: (0.25 * lam) * v, w, ()), ax0, ax1, direction))
            means.append(float(_torch_mean(w)))
        w_diag_means = list(zip(means[0::2], means[1::2], strict=True))   # (+1, -1) of each pair of axes

        def matvec(v, _wa=w_axis_list, _wdi=w_diag_list):
            return _apply_reweighted_operator(v, valid_f, _wa, _wdi, shape)

        symbol = _mean_weight_fourier_symbol(shape, lam_perp, lam_pe, w_axis_means,
                                        w_diag_means, ndim, dev)
        inv_sym = _rfft_half(1.0 / torch.clamp(symbol, min=1e-8))
        nw = _num_threads()

        def precond(r, _is=inv_sym, _nw=nw):
            return _torch_irfft(_torch_rfft(r.reshape(shape), _nw) * _is, shape, _nw).reshape(-1)

        u_new = _torch_conjugate_gradient(matvec, precond, rhs, u.reshape(-1), cg_tol, cg_maxiter,
                       row=shape[-1]).reshape(shape)
        change = float(torch.sqrt(_torch_mean((u_new - u) ** 2)))
        u = u_new
        if verbose:
            print(f"  ARTUR {it+1}/{n_artur}: change={change:.5f}  "
                  f"xPE_noise={_torch_cross_pe_grad_std(u, ndim):.4f}")
        if change < 1e-5:
            break

    return u.cpu().numpy()


# ============================================================================
# Stage 4: fluid CDF-SSD refinement
# ============================================================================
# Stage 4 changes the field step by step to reduce the sum of squared differences (SSD) between
# the two corrected images. Each step is smoothed with a Gaussian and scaled so that the largest
# change is the level's ``max_step``. Every ``denoise_every`` steps the field is denoised
# without blurring its edges. Coarse levels run first (FLUID_SCHEDULE).

# -- image helpers ----------------------------------------------------------

_GAUSS_KERNELS = {}


def _gaussian_filter_torch(x, sigmas, order=None):
    """``_gaussian_filter_threaded`` on a torch tensor, on its device: one axis at a time, edge
    values repeated, cut off at 4 sigma as in SciPy. It sums in float32 where SciPy sums in
    float64, so it matches ``_gaussian_filter_threaded`` to rounding, not bit for bit. Each axis
    is a 2-D convolution over a batch of slices, which is far faster than a 3-D convolution on
    MPS and no slower on CUDA."""
    nd = x.ndim
    y = x if nd == 3 else x.reshape((1,) * (3 - nd) + tuple(x.shape))
    off = 3 - nd
    for ax in (range(nd) if order is None else order):
        sg = float(sigmas[ax])
        if not sg > 1e-15:
            continue
        key = (sg, str(x.device), x.dtype)
        w = _GAUSS_KERNELS.get(key)
        if w is None:
            r = int(4.0 * sg + 0.5)
            k = np.exp(-0.5 / (sg * sg) * np.arange(-r, r + 1, dtype=np.float64) ** 2)
            w = _GAUSS_KERNELS[key] = torch.as_tensor(k / k.sum(), dtype=x.dtype, device=x.device)
        r = (w.numel() - 1) // 2
        a = ax + off
        if a == 2:                                 # along the last axis: slices are (B, 1, H, W)
            z = F.conv2d(F.pad(y.unsqueeze(1), (r, r, 0, 0), mode="replicate"), w.view(1, 1, 1, -1))
            y = z.squeeze(1)
        else:                                      # bring the axis to H, the other leading one to the batch
            z = (y if a == 1 else y.transpose(0, 1)).unsqueeze(1)
            z = F.conv2d(F.pad(z, (0, 0, r, r), mode="replicate"), w.view(1, 1, -1, 1)).squeeze(1)
            y = z if a == 1 else z.transpose(0, 1)
    return y.reshape(x.shape)


def _gaussian_filter_threaded(x, sigmas, order=None):
    """``scipy.ndimage.gaussian_filter(x, sigmas, mode="nearest")`` run on slabs in threads, with
    bit-identical output. ``order``: the order in which the axes are filtered (default 0, 1,
    ...). Intermediate results are rounded to ``x.dtype``, so the order changes the last digits."""
    from scipy.ndimage import gaussian_filter1d
    pool, nt = _pool()
    cur, out = x, None
    for ax in (range(x.ndim) if order is None else order):
        sg = float(sigmas[ax])
        if not sg > 1e-15:
            continue
        if out is None:
            out = np.empty(x.shape, dtype=x.dtype)
        cax = max((k for k in range(x.ndim) if k != ax), key=lambda k: x.shape[k])
        m = x.shape[cax]
        cuts = _slab_boundaries(m, nt)

        def job(i, cur=cur, out=out, ax=ax, sg=sg, cax=cax, cuts=cuts):
            if cuts[i + 1] > cuts[i]:
                sl = [slice(None)] * x.ndim
                sl[cax] = slice(cuts[i], cuts[i + 1])
                sl = tuple(sl)
                gaussian_filter1d(cur[sl], sg, axis=ax, output=out[sl], mode="nearest")
        list(pool.map(job, range(nt)))
        cur = out
    return x.copy() if out is None else out


def _smooth_fwhm_mm(v, fwhm_mm, vox_mm):
    """Gaussian smoothing of a float32 volume, FWHM in mm."""
    if fwhm_mm <= 0:
        return v
    sig = fwhm_mm / math.sqrt(8 * math.log(2))
    return _gaussian_filter_threaded(v, [sig / d for d in vox_mm])


def _block_subsample(v, ss):
    """Average a 3-D volume over blocks of ``ss`` voxels per axis (float32). The far faces are
    padded with their edge values up to a multiple of ``ss``."""
    if ss <= 1:
        return v
    pads = [(0, (ss - s % ss) % ss) for s in v.shape]
    if any(p[1] for p in pads):
        v = np.pad(v, pads, mode="edge")
    a, b, c = v.shape
    return v.reshape(a // ss, ss, b // ss, ss, c // ss, ss).mean(
        axis=(1, 3, 5)
    ).astype(np.float32)


def _upsample(f, target):
    """Trilinear interpolation of the 3-D array ``f`` onto a grid of shape ``target``."""
    ft = torch.from_numpy(f)[None, None]
    return F.interpolate(ft, size=list(target), mode="trilinear",
                         align_corners=True)[0, 0].numpy()


# -- edge-aware field denoise -----------------------------------------------

def _edge_preserving_denoise(u, axes, delta, n_it=4, dt=0.2):
    """Denoise the field without blurring its edges (Perona-Malik diffusion along ``axes``, the
    axes across PE).

    Each iteration moves every voxel towards its neighbours, u <- u + dt * div(w * grad u),
    where a difference d has the weight w(d) = 1 / sqrt(1 + (d / delta)^2). Where the field is
    flat, the noise is smoothed away; where it changes sharply (differences much larger than
    ``delta``, as at the air-tissue boundary near the sinuses), it is left alone. The PE axis is
    not touched, because the field's changes along PE are mostly real. Without this step Stage 4
    puts fine-scale noise into the field as it reduces the image difference.
    ``u``: torch tensor; a new tensor is returned.
    """
    if u.device.type == "cpu":
        # NumPy, not torch: torch's square root differs in the last digit between builds, and
        # NumPy gives the same field on every platform. The work is split into slabs, one per
        # thread, cut so that no slab needs values from its neighbours.
        pool, nt = _pool()
        un = u.numpy()
        nd = un.ndim
        for _ in range(n_it):
            upd = np.zeros_like(un)
            for ax in axes:
                cax = max((k for k in range(nd) if k != ax), key=lambda k: un.shape[k])
                m = un.shape[cax]
                cuts = _slab_boundaries(m, nt)
                lo, hi = [slice(None)] * nd, [slice(None)] * nd
                lo[ax], hi[ax] = slice(0, -1), slice(1, None)

                def job(i, un=un, upd=upd, ax=ax, cax=cax, cuts=cuts, lo=tuple(lo), hi=tuple(hi)):
                    if cuts[i + 1] > cuts[i]:
                        sl = [slice(None)] * nd
                        sl[cax] = slice(cuts[i], cuts[i + 1])
                        sl = tuple(sl)
                        d = np.diff(un[sl], axis=ax)
                        flux = (1.0 / np.sqrt(1.0 + (d / delta) ** 2)) * d
                        up = upd[sl]
                        up[lo] += flux
                        up[hi] -= flux
                list(pool.map(job, range(nt)))
            un = un + dt * upd
        return torch.from_numpy(un)
    for _ in range(n_it):
        upd = torch.zeros_like(u)
        for ax in axes:
            d = u.diff(dim=ax)
            flux = torch.rsqrt(1.0 + (d / delta) ** 2) * d
            m = d.shape[ax]
            upd.narrow(ax, 0, m).add_(flux)
            upd.narrow(ax, 1, m).sub_(flux)
        u = u + dt * upd
    return u


# -- the SSD of the corrected pair and its gradient ---------------------------

def _cdf_lines(img_lines):
    """Cumulative sums along the lines: (N, n) -> (N, n + 1)."""
    N, n = img_lines.shape
    cdf = torch.zeros(N, n + 1, device=img_lines.device, dtype=img_lines.dtype)
    cdf[:, 1:] = torch.cumsum(torch.clamp(img_lines, min=0.0), dim=1)
    return cdf


def _left_index(me, n):
    """Index (as float) of the voxel edge to the left of each mapped edge, and f + 0.5. The same as
    ``searchsorted(arange(n + 1) - 0.5, me).clamp(1, n) - 1``, without the search.

    With f = floor(me), the first edge not below me is f + 1 if me <= f + 0.5 and f + 2
    otherwise; f + 0.5 and the comparison are exact in floating point. Do not use floor(me +
    0.5): in float32 it lands on the wrong side for edges on or near the grid, which is
    everywhere the displacement is zero, and Stage 4 amplifies the difference."""
    f = torch.floor(me)
    thr = f + 0.5
    f.add_(me > thr).clamp_(0, n - 1)
    return f, thr


def _pullback_cached(cdf, mapped_edges, lo, hi):
    """Differentiable mass-conserving CDF pullback of the lines whose CDF is ``cdf``
    (differentiable in ``mapped_edges`` and ``cdf``)."""
    n = cdf.shape[1] - 1
    me = torch.clamp(mapped_edges, lo, hi)
    with torch.no_grad():
        f, _ = _left_index(me, n)
        x_l = f - 0.5
        il = f.long()
    c_l = torch.gather(cdf, 1, il)
    c_r = torch.gather(cdf, 1, il + 1)
    w = me - x_l                                   # the edges are one voxel apart: no division
    cm = c_l + w * (c_r - c_l)
    return torch.abs(cm[:, 1:] - cm[:, :-1])


_BLOCK_LINES = int(os.environ.get("SUCOR_BLOCK_LINES", "1024"))   # PE lines per block of ``_FluidSSD.value_grad``
_BLOCK_WORKERS = int(os.environ.get("SUCOR_BLOCK_WORKERS", "4"))  # threads that share its blocks


class _FluidSSD:
    """SSD between the two corrected images of one level and its gradient in the field,
    PE last. The PE+ image's CDF is computed once; so is the PE- image's unless that
    image changes at every step (joint motion, ``b_pe=None``)."""

    def __init__(self, a_pe, b_pe=None):
        self.shape = tuple(a_pe.shape)
        self.n = n = self.shape[-1]
        self.N = N = int(np.prod(self.shape[:-1]))
        dt, dev = a_pe.dtype, a_pe.device
        self.cdf_a = _cdf_lines(a_pe.reshape(N, n))
        self.cdf_b = None if b_pe is None else _cdf_lines(b_pe.reshape(N, n))
        orig = torch.arange(n + 1, device=dev, dtype=dt) - 0.5
        self.lo, self.hi = float(orig[0]), float(orig[-1])
        self.edges = orig.unsqueeze(0)
        self.den = 4.0 * N * n
        self.g0 = torch.ones((), device=dev, dtype=dt) / self.den

    def _edges_field(self, U):
        """Voxel-centre displacements (N, n) -> voxel-edge displacements (N, n + 1)."""
        N, n = U.shape[0], self.n
        ue = torch.empty(N, n + 1, device=U.device, dtype=U.dtype)
        mid = ue[:, 1:-1]
        mid.copy_(U[:, :-1]).add_(U[:, 1:]).mul_(0.5)
        # The two edges at the ends of a line take the displacement of the edge next to them,
        # not of the end voxel. Otherwise the data at the ends of the FOV could drive a ripple
        # (+a, -a, ...) along the whole line. Lines of 2 voxels have no inner edge to copy.
        if n > 2:
            ue[:, 0] = ue[:, 1]
            ue[:, -1] = ue[:, -2]
        else:
            ue[:, 0] = U[:, 0]
            ue[:, -1] = U[:, -1]
        return ue

    def _arm_terms(self, cdf, raw):
        """One arm: (differences of the CDF at the mapped edges ``raw``, the CDF's slope
        there, where ``raw`` is inside the field of view)."""
        n = self.n
        me = torch.clamp(raw, self.lo, self.hi)
        f, buf = _left_index(me, n)
        il = f.long()
        torch.sub(f, 0.5, out=buf)                 # position of the voxel edge on the left
        torch.sub(me, buf, out=buf)                # distance from it: the interpolation weight
        c_l = torch.gather(cdf, 1, il)
        slope = torch.gather(cdf[:, 1:], 1, il).sub_(c_l)
        buf.mul_(slope).add_(c_l)                  # CDF at the mapped edges
        D = buf[:, 1:] - buf[:, :-1]
        return D, slope, raw.eq(me)                # eq: inside the clamp, where its gradient is 1

    def _block_residual_and_gradient(self, U, cdf_a, cdf_b):
        """(residual a - b, gradient) of a block of lines; every operation is per line."""
        N, n = U.shape[0], self.n
        ue = self._edges_field(U)
        Da, sa, ma = self._arm_terms(cdf_a, self.edges + ue)
        Db, sb, mb = self._arm_terms(cdf_b, self.edges - ue)
        res = Da.abs() - Db.abs()
        per = res.mul(2.0).mul_(self.g0)

        def back(D, slope, mask):
            gD = torch.sgn(D).mul_(per)
            gc = torch.zeros(N, n + 1, device=D.device, dtype=D.dtype)
            gc[:, 1:] = gD
            gc[:, :-1].sub_(gD)
            return gc.mul_(slope).mul_(mask)
        gue = back(Da, sa, ma).add_(back(Db, sb, mb))
        g = torch.zeros(N, n, device=U.device, dtype=U.dtype)
        extrap = n > 2
        if extrap:                                 # adjoint of the FOV-end edges of _edges_field: they
            gue = gue.clone()                      # are copies of the interior edges next to them
            gue[:, 1].add_(gue[:, 0])
            gue[:, -2].add_(gue[:, -1])
        h = gue[:, 1:-1] * 0.5
        g[:, :-1] = h
        g[:, 1:].add_(h)
        if not extrap:
            g[:, 0].add_(gue[:, 0])
            g[:, -1].add_(gue[:, -1])
        return res, g

    def value_grad(self, u):
        """(SSD as a 0-d tensor, gradient with u's shape), computed directly, without autograd.
        ``u``: contiguous, PE last.

        On the CPU the lines are processed in blocks on the thread pool. Many of the torch
        operations here run on one thread, and a block fits in the processor's cache where a
        pass over the whole volume does not. The values do not depend on the blocks; the SSD is
        summed over the whole residual."""
        N, n = self.N, self.n
        U = u.reshape(N, n)
        rows = _BLOCK_LINES
        if u.device.type != "cpu" or 2 * rows >= N or _num_threads() == 1:
            res, g = self._block_residual_and_gradient(U, self.cdf_a, self.cdf_b)
            return (res ** 2).sum() / self.den, g.reshape(self.shape)
        pool, nt = _pool()
        nt = min(nt, _BLOCK_WORKERS)               # more threads contend (interpreter lock, memory)
        res = torch.empty(N, n, dtype=u.dtype)
        g = torch.empty(N, n, dtype=u.dtype)
        cuts = _slab_boundaries(N, nt)

        def job(i):
            for r0 in range(cuts[i], cuts[i + 1], rows):
                sl = slice(r0, min(r0 + rows, cuts[i + 1]))
                res[sl], g[sl] = self._block_residual_and_gradient(
                    U[sl], self.cdf_a[sl], self.cdf_b[sl])
        list(pool.map(job, range(nt)))
        return (res ** 2).sum() / self.den, g.reshape(self.shape)

    def _residual(self, u, b_pe, rows=slice(None)):
        """Difference of the two corrected images on the lines ``rows``, with the PE- image
        given; differentiable in ``u`` and ``b_pe``."""
        n = self.n
        ue = self._edges_field(u.reshape(-1, n))
        ca = _pullback_cached(self.cdf_a[rows], self.edges + ue, self.lo, self.hi)
        cb = _pullback_cached(_cdf_lines(b_pe.reshape(-1, n)), self.edges - ue, self.lo, self.hi)
        return ca - cb

    def value_grad_motion(self, u, pe, vol, world, spacing, offset, rot, shift):
        """SSD when the PE- image is ``vol`` moved rigidly: for the point x of ``world`` it is
        sampled at the voxel coordinates ``(rot @ x + shift - offset) / spacing``, that is
        out(x) = vol(A x). ``u``: PE last; ``world``: (X, Y, Z, 3), original orientation, ``pe``
        its PE axis. Returns (SSD, gradient in ``u``, in ``rot``, in ``shift``).

        The volume is differentiated in slabs on the thread pool, one slab per thread. The
        values do not depend on the slabs: the SSD and the two motion gradients are summed over
        the whole volume."""
        n, lead = self.n, self.shape[0]
        per = self.N // lead                       # lines per index of the leading axis
        ax = 0 if pe != 0 else 1                   # that axis in the original orientation
        res = torch.empty(self.N, n, dtype=u.dtype, device=u.device)
        gu = torch.empty_like(u)
        gy = torch.empty_like(world)
        grot = torch.empty(*world.shape, 3, dtype=world.dtype, device=world.device)

        def job(sl):
            m = sl.stop - sl.start
            rows = slice(sl.start * per, sl.stop * per)
            w = world.narrow(ax, sl.start, m)
            j = ((w[..., None, :] * rot).sum(-1) + shift - offset) / spacing
            with torch.enable_grad():
                ub = u[sl].requires_grad_(True)
                j.requires_grad_(True)
                b = torch.movedim(_sample_coords(vol, j), pe, -1)
                r = self._residual(ub, b, rows)
                gu[sl], gj = torch.autograd.grad((r ** 2).sum() / self.den, [ub, j])
            res[rows] = r.detach()
            g = gj / spacing                       # adjoint of the affine map, up to the sums over the volume
            gy.narrow(ax, sl.start, m).copy_(g)
            grot.narrow(ax, sl.start, m).copy_(g[..., None] * w[..., None, :])

        nt = _num_threads()
        with torch.no_grad():
            if u.device.type != "cpu" or nt == 1:
                job(slice(0, lead))
            else:
                cuts = _slab_boundaries(lead, min(lead, nt))
                pool, _ = _pool()
                list(pool.map(job, map(slice, cuts[:-1], cuts[1:])))
            ssd = (res ** 2).sum() / self.den
            return ssd, gu, grot.sum_to_size(3, 3), gy.sum_to_size(3)


# -- joint motion (Stage 0) ----------------------------------------------------

def _rigid_transform_from_params(theta, centre, pe_axis):
    """4x4 world transform (torch) from (rotvec[3], cross-PE translation[2])."""
    w = theta[:3]
    th2 = (w * w).sum()
    K = torch.zeros(3, 3, dtype=theta.dtype)
    K = K.index_put((torch.tensor([0, 0, 1, 1, 2, 2]), torch.tensor([1, 2, 0, 2, 0, 1])),
                    torch.stack([-w[2], w[1], w[2], -w[0], -w[1], w[0]]))
    th = torch.sqrt(th2 + 1e-30)
    a = torch.where(th2 < 1e-8, 1 - th2 / 6, torch.sin(th) / th)
    b = torch.where(th2 < 1e-8, 0.5 - th2 / 24, (1 - torch.cos(th)) / (th2 + 1e-30))
    R = torch.eye(3, dtype=theta.dtype) + a * K + b * (K[:, :, None] * K[None, :, :]).sum(1)
    cross = [k for k in range(3) if k != pe_axis]
    t = torch.zeros(3, dtype=theta.dtype).index_put((torch.tensor(cross),), theta[3:5])
    c = torch.as_tensor(centre, dtype=theta.dtype)
    top = torch.cat([R, (t + c - (R * c).sum(1))[:, None]], dim=1)
    return torch.cat([top, torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=theta.dtype)], dim=0)


def _trilinear_interpolate(vol_t, j):
    """Trilinear interpolation of ``vol_t`` at the voxel coordinates ``j`` (..., 3), zero outside.
    Same result as ``F.grid_sample(..., padding_mode="zeros", align_corners=True)``, for devices
    that lack the 3-D version. Differentiable in ``j`` and ``vol_t``."""
    shp = j.shape[:-1]
    j = j.reshape(-1, 3)
    n = vol_t.shape
    base = torch.floor(j).detach()
    f = j - base
    i0 = base.long()
    flat = vol_t.reshape(-1)
    out = None
    for da in (0, 1):
        for db in (0, 1):
            for dc in (0, 1):
                ia, ib, ic = i0[:, 0] + da, i0[:, 1] + db, i0[:, 2] + dc
                ok = (ia >= 0) & (ia < n[0]) & (ib >= 0) & (ib < n[1]) & (ic >= 0) & (ic < n[2])
                w = ((f[:, 0] if da else 1 - f[:, 0]) * (f[:, 1] if db else 1 - f[:, 1])
                     * (f[:, 2] if dc else 1 - f[:, 2])) * ok
                v = flat[(ia.clamp(0, n[0] - 1) * n[1] + ib.clamp(0, n[1] - 1)) * n[2] + ic.clamp(0, n[2] - 1)]
                out = w * v if out is None else out + w * v
    return out.reshape(shp)


def _rigid_parts(A, like):
    """Rotation and translation of the 4x4 transform ``A``, with the dtype and device of
    ``like``. Differentiable in ``A``."""
    # convert the dtype first, then move: MPS cannot hold float64
    return A[:3, :3].to(like.dtype).to(like.device), A[:3, 3].to(like.dtype).to(like.device)


def _sample_coords(vol_t, j):
    """``vol_t`` interpolated at the voxel coordinates ``j`` (..., 3); trilinear, zero
    outside. Differentiable in ``j``."""
    if vol_t.device.type == "mps":                 # no 3-D grid_sample there
        return _trilinear_interpolate(vol_t, j.to(vol_t.dtype))
    n = torch.as_tensor(vol_t.shape, dtype=j.dtype, device=j.device)
    g = (2 * j / (n - 1) - 1).flip(-1).to(vol_t.dtype)
    return F.grid_sample(vol_t[None, None], g[None], mode="bilinear", padding_mode="zeros",
                         align_corners=True)[0, 0]


# -- one level, all levels -------------------------------------------------------

def _run_stage4_level(field_lv, plus_t, minus_t, pe_axis, n_steps, sigma_cross, sigma_pe, max_step,
               denoise_every=10, motion=None, momentum=_DEFAULT, patience=None):
    """One level of Stage 4: gradient descent on the SSD between the two corrected images.

    ``field_lv``: float32 field of the level, original orientation; ``plus_t``, ``minus_t``: the
    level's images (torch, on the device the level runs on). ``motion``: the rigid motion of the
    PE- image estimated with the field (see ``fluid_refine``), stepped by Adam.

    Each step moves along a running sum of the gradients, ``m <- momentum * m + g``, which is
    kept across the denoise steps. The level stops when the SSD has not improved by
    TUNE["s4_tol"] (relative) for ``patience`` steps (default ``STAGE4_PATIENCE``), or after
    TUNE["s4_max_scale"] times the schedule's ``n_steps``. So the number of steps depends on
    convergence, not on the schedule.

    On the CPU the field does not depend on the thread count. On another device every step stays
    on the device; the smoothing is then done in float32, and the result is close to the CPU's
    but not identical, because rounding differences grow over the steps.
    Returns (field, diagnostics)."""
    dev = plus_t.device
    cpu = dev.type == "cpu"
    ndim = field_lv.ndim
    pe = pe_axis % ndim
    a_pe = torch.movedim(plus_t, pe, -1)
    b_pe = torch.movedim(minus_t, pe, -1)
    u = torch.from_numpy(np.array(np.moveaxis(field_lv, pe, -1), dtype=np.float32, order="C")).to(dev)
    # Where each original axis sits once PE is moved last. The smoothing and the denoise go
    # through the axes in the original order, because the order changes the last digits of the
    # result.
    pos = [ndim - 1 if k == pe else k - (k > pe) for k in range(ndim)]
    sig = [sigma_cross] * ndim
    sig[ndim - 1] = sigma_pe
    pm_axes = [pos[k] for k in range(ndim) if k != pe]
    # The denoise's edge threshold: the noise of the field's changes across PE.
    # ``_cross_pe_grad_std`` skips the last axis, so PE is moved there first.
    delta = max(TUNE["pm_tau"] * _cross_pe_grad_std(np.moveaxis(field_lv, pe, -1), ndim), 0.05)

    patience = STAGE4_PATIENCE if patience is None else int(patience)
    momentum = STAGE4_MOMENTUM if momentum is _DEFAULT else momentum
    max_steps = int(n_steps * TUNE["s4_max_scale"])

    fs = _FluidSSD(a_pe, None if motion is not None else b_pe)
    if motion is not None:
        motion_opt = torch.optim.Adam([
            {"params": [motion["rot"]], "lr": motion["lr_rot"]},
            {"params": [motion["trans"]], "lr": motion["lr_trans"]}])

        def value_grad_motion(backward=True):
            """(SSD, its gradient in the field); the motion parameters receive theirs."""
            A = _rigid_transform_from_params(torch.cat([motion["rot"], motion["trans"]]),
                                             motion["centre"], pe)
            rot, shift = _rigid_parts(A, motion["world"])
            ssd, g, grot, gshift = fs.value_grad_motion(
                u, pe, motion["vol"], motion["world"], motion["spacing"], motion["offset"],
                rot.detach(), shift.detach())
            if backward:
                torch.autograd.backward([rot, shift], [grot, gshift])   # on to the motion parameters
            return ssd, g

    ssd0 = None
    if max_steps < 1:                              # a level without steps reports its SSD
        with torch.no_grad():
            ssd0 = float(fs.value_grad(u)[0] if motion is None else value_grad_motion(backward=False)[0])
    ssd_last = ssd0

    t0 = time.time()
    nit = 0
    m_acc = None
    best_ssd, since_best = float("inf"), 0
    for step in range(max_steps):
        if motion is None:
            with torch.no_grad():
                ssd, g = fs.value_grad(u)
        else:
            motion_opt.zero_grad()
            ssd, g = value_grad_motion()
            motion_opt.step()
        ssd_last = float(ssd)
        if step == 0:
            ssd0 = ssd_last                        # the first step's value is the start's

        with torch.no_grad():
            m_acc = g if m_acc is None else m_acc.mul_(momentum).add_(g)
            if cpu:
                gs = torch.from_numpy(_gaussian_filter_threaded(m_acc.numpy(), sig, order=pos))
            else:
                gs = _gaussian_filter_torch(m_acc, sig, order=pos)
            g_max = gs.abs().max().cpu().numpy()[()]
            if g_max > 1e-12:
                gs.mul_(float(max_step / g_max))
            u -= gs
            if (step + 1) % denoise_every == 0:
                u = _edge_preserving_denoise(u, pm_axes, delta, n_it=TUNE["pm_iters"])

        nit = step + 1
        if ssd_last < best_ssd * (1.0 - TUNE["s4_tol"]):
            best_ssd, since_best = ssd_last, 0
        else:
            since_best += 1
        if since_best >= patience:
            break

    out = np.ascontiguousarray(torch.movedim(u.detach(), -1, pe).cpu().numpy())
    return out, {"ssd0": ssd0, "ssd": ssd_last, "nit": nit, "max_steps": max_steps,
                     "early_stop": (nit < max_steps), "dt": time.time() - t0}


def _remove_folds(u, pe_axis, bound=None):
    """Remove folds: the field closest to ``u`` (least squares) whose change between neighbouring
    voxels along PE is at most ``bound``.

    With that limit, x + u and x - u both keep the order of the voxels along PE, so neither
    image folds: the Jacobians J and 2 - J of ``compute_jacobian_map`` are both at least 1 -
    bound. Each PE line is treated on its own and solved exactly. With v = u + bound * i, the
    lower limit says that v never decreases, which is isotonic regression
    (pool-adjacent-violators); the upper limit is the same for u - bound * i; Dykstra's
    alternation between the two satisfies both. The field changes only around the violations,
    and every line keeps its mean. Lines without a violation, nearly all in practice, are
    returned untouched. Returns (field, number of lines changed).
    """
    from scipy.optimize import isotonic_regression
    c = (1.0 - FOLD_EPS) if bound is None else float(bound)
    up = np.moveaxis(u, pe_axis, -1)
    n = up.shape[-1]
    tol = 1e-5                                      # float32 round-off of a projected field
    bad = (np.abs(np.diff(up, axis=-1)) > c + tol).any(axis=-1)
    if not bad.any():
        return u, 0
    out = np.moveaxis(u.copy(), pe_axis, -1)        # view on the copy
    ramp = c * np.arange(n, dtype=np.float64)
    lines = up[bad].astype(np.float64)
    for k in range(lines.shape[0]):
        y = lines[k]
        d = np.diff(y)
        lo, hi = (d < -c).any(), (d > c).any()
        if lo and not hi:
            y = isotonic_regression(y + ramp).x - ramp
        elif hi and not lo:
            y = ramp - isotonic_regression(ramp - y).x
        else:                                       # both bounds active on this line: Dykstra
            p = np.zeros(n)
            q = np.zeros(n)
            for _ in range(500):
                a = isotonic_regression(y + p + ramp).x - ramp
                p = y + p - a
                y_new = ramp - isotonic_regression(ramp - (a + q)).x
                q = a + q - y_new
                moved = np.abs(y_new - y).max()
                y = y_new
                if moved < 1e-7 and np.abs(np.diff(y)).max() <= c + 1e-9:
                    break
        # float32 round-off of the field must not put a difference back over the bound
        y32 = y.astype(out.dtype)
        if np.abs(np.diff(y32.astype(np.float64))).max() >= 1.0:
            m = y.mean()
            y32 = (m + (y - m) * (1.0 - 1e-6)).astype(out.dtype)
        lines[k] = y32
    out[bad] = lines.astype(out.dtype)
    return np.moveaxis(out, -1, pe_axis), int(bad.sum())


@_with_thread_context
@_blas_single_thread
def fluid_refine(plus_np, minus_np, init_field, pe_axis, voxel_sizes,
                 schedule=None, device="cpu", verbose=False, denoise_every=10,
                 joint_motion=None, momentum=_DEFAULT, patience=None, project=True):
    """Stage 4: refine the field until the two corrected images agree, from coarse to fine.

    Parameters
    ----------
    plus_np, minus_np : 3-D arrays in original orientation.
    init_field : 3-D displacement field, original orientation, in voxels.
    pe_axis : int, the phase-encoding axis.
    voxel_sizes : (vx, vy, vz) in mm.
    schedule : the levels (default: TUNE["schedule"] or FLUID_SCHEDULE, scaled by the
        TUNE["s4_*"] values; a schedule given here is used as it is).
    denoise_every : the field is denoised (``_edge_preserving_denoise``) every this many steps
        of a level.
    momentum, patience : the optimiser of each level (``_run_stage4_level``).
    project : remove folds from the final field, |du/dPE| <= 1 - FOLD_EPS
        (``_remove_folds``).
    joint_motion : None, or {"centre": head centre in world mm} to estimate a rigid motion of
        ``minus_np`` together with the field at every level. It is returned as info["joint_A"]; the
        aligned image is minus(A x).

    Returns (field, info); info["fold_lines"] is the number of PE lines changed in removing
    folds.
    """
    stage4 = schedule is None                      # Stage 4 proper (Stage 0 passes its own levels)
    voxel_sizes = _float_voxel_sizes(voxel_sizes)
    device = resolve_device(device)
    if schedule is None:
        schedule = TUNE["schedule"] or FLUID_SCHEDULE
    shape = plus_np.shape
    pe = pe_axis % len(shape)

    sf = 100.0 / (0.5 * (float(plus_np.mean()) + float(minus_np.mean())))
    plus_sc = (plus_np * sf).astype(np.float32)
    minus_sc = (minus_np * sf).astype(np.float32)

    # C order: the block averages below add in memory order, so the layout changes the last
    # digits
    field = np.ascontiguousarray(init_field, dtype=np.float32)
    levels = []
    t_start = time.time()
    if joint_motion is not None:
        gdt = torch.float32 if device.type == "mps" else torch.float64   # the rigid grid's precision
        th_rot = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        th_trans = torch.zeros(2, dtype=torch.float64, requires_grad=True)

    for lvl, params in enumerate(schedule):
        ss, fwhm, n_steps, sig_c, sig_pe, max_step = params
        if stage4:
            fwhm = fwhm * TUNE["s4_fwhm"]
            sig_c, sig_pe, max_step = sig_c * TUNE["s4_sigma"], sig_pe * TUNE["s4_sigma"], max_step * TUNE["s4_step"]
            sig_pe = max(sig_pe, STAGE4_PE_SIGMA_MIN)
        vox_ss = [v * ss for v in voxel_sizes]
        plus_lv = _smooth_fwhm_mm(_block_subsample(plus_sc, ss), fwhm, vox_ss)
        minus_lv = _smooth_fwhm_mm(_block_subsample(minus_sc, ss), fwhm, vox_ss)

        field_lv = _smooth_fwhm_mm(_block_subsample(field, ss), fwhm, vox_ss) / ss
        plus_t = torch.from_numpy(plus_lv).to(device)
        minus_t = torch.from_numpy(minus_lv).to(device)

        motion = None
        if joint_motion is not None:
            # World coordinates (mm) of the level's voxel centres. The PE- image is always
            # interpolated from the full-resolution grid. Interpolating from the level's own
            # grid would blur the image more the further it is shifted, which biases the motion
            # estimate: a pair without motion then reports about 0.3 degrees of rotation.
            sp_lv = torch.tensor(vox_ss, dtype=gdt, device=device)
            off_lv = torch.tensor([(ss - 1) / 2.0 * v for v in voxel_sizes], dtype=gdt, device=device)
            idx = torch.stack(torch.meshgrid(*[torch.arange(n, dtype=gdt, device=device) for n in minus_lv.shape],
                                             indexing="ij"), -1)
            motion = {"rot": th_rot, "trans": th_trans, "centre": joint_motion["centre"],
                      "world": idx * sp_lv + off_lv,
                      "vol": minus_t if ss == 1 else torch.from_numpy(
                          _smooth_fwhm_mm(minus_sc, fwhm, voxel_sizes)).to(device),
                      "spacing": torch.tensor([float(v) for v in voxel_sizes], dtype=gdt, device=device),
                      "offset": torch.zeros(3, dtype=gdt, device=device),
                      "lr_rot": JOINT_LR_ROT * ss, "lr_trans": JOINT_LR_TRANS * ss}
        field_lv, info = _run_stage4_level(
            field_lv, plus_t, minus_t, pe, n_steps, sig_c, sig_pe, max_step,
            denoise_every=denoise_every, motion=motion, momentum=momentum, patience=patience,
        )
        info["level"] = lvl + 1
        info["ss"] = ss
        info["fwhm"] = fwhm
        levels.append(info)

        if verbose:
            es = " STOP" if info.get("early_stop") else ""
            it_s = f"{info['nit']}/{info['max_steps']}"
            print(f"  [{lvl+1}/{len(schedule)}] ss={ss} fwhm={fwhm:.0f} "
                  f"ssd {info['ssd0']:.1f}->{info['ssd']:.1f} "
                  f"iter={it_s}{es} dt={info['dt']:.1f}s")

        field = _upsample(field_lv, shape) * ss if ss > 1 else field_lv

    fold_lines = 0
    if project:                                    # after the last upsampling
        field, fold_lines = _remove_folds(field, pe)
    total = time.time() - t_start
    if verbose:
        print(f"  total: {total:.1f}s")
    out = {"levels": levels, "total_time": total, "fold_lines": fold_lines,
               "total_iter": sum(lv["nit"] for lv in levels), "final_ssd": levels[-1]["ssd"]}
    if joint_motion is not None:
        with torch.no_grad():
            out["joint_A"] = _rigid_transform_from_params(torch.cat([th_rot, th_trans]),
                                                  joint_motion["centre"], pe).numpy()
    return field, out


# ============================================================================
# Stage 0: motion between the two images
#
# The field moves the two images in opposite directions along PE. Head motion between the two
# acquisitions moves them differently, and the later stages would mistake it for field: the
# result is a rough, folded field and a poor correction. On HCP this was the main cause of
# failures, so the motion is estimated and removed first.
# ============================================================================

def _head_mask(vol):
    return vol > 0.075 * np.percentile(vol, 99)


def _float_voxel_sizes(voxel_sizes):
    """``voxel_sizes`` as Python floats. NIfTI headers give them as NumPy float32 values, and
    arithmetic with those stays in float32, which changes the last digits of the smoothing
    widths and so of the field."""
    return [float(v) for v in voxel_sizes]


def _world_affine(voxel_sizes):
    """4x4 transform from voxel indices to millimetres: the voxel sizes on the diagonal."""
    return np.diag([float(v) for v in voxel_sizes] + [1.0])


def _apply_world_affine(vol, A, ref_shape, voxel_sizes, grid_aff=None, order=None):
    """Resample ``vol`` through the world transform ``A`` onto the ``ref_shape`` grid: out(x) =
    vol(A x), zero outside. ``order`` is the spline order (default ``ARM_RESAMPLE_ORDER``).
    Values that the cubic spline puts below zero are clipped, because the later stages need
    non-negative images."""
    from scipy.ndimage import affine_transform
    aff = _world_affine(voxel_sizes) if grid_aff is None else grid_aff
    order = ARM_RESAMPLE_ORDER if order is None else int(order)
    M = np.linalg.inv(aff) @ np.asarray(A, np.float64) @ aff
    out = affine_transform(np.asarray(vol, np.float32), M[:3, :3], offset=M[:3, 3],
                           output_shape=tuple(ref_shape), order=order, mode="grid-constant", cval=0.0)
    return np.maximum(out, 0.0, out=out) if order > 1 else out


def _field_in_moving_frame(field, A, voxel_sizes):
    """The field (on the PE+ grid, original orientation) moved onto the PE- image's own grid.

    ``A`` is the transform of ``_apply_world_affine``: the aligned PE- image is ``b(A x)``, so
    the PE- point ``y`` is the PE+ point ``A^-1 y``, and the field there is ``field(A^-1 y)``.
    The field is one number per point of the head and moves with the head. Each image is
    displaced along its own PE axis, so the values are only resampled, not rotated. Cubic
    B-spline; edge values are extended past the field of view."""
    from scipy.ndimage import affine_transform
    aff = _world_affine(voxel_sizes)
    Minv = np.linalg.inv(np.linalg.inv(aff) @ np.asarray(A, np.float64) @ aff)
    return affine_transform(np.asarray(field, np.float64), Minv[:3, :3], offset=Minv[:3, 3],
                            output_shape=field.shape, order=3, mode="nearest")


def minus_to_plus(img_minus, info, voxel_sizes):
    """``sucor()``'s corrected PE- output moved onto the PE+ grid (cubic B-spline, per volume).

    ``info`` is the ``info_out`` dict of that ``sucor()`` call. The PE- image is returned on its
    own grid; this is the move needed to compare it voxel by voxel with the PE+ output, or to
    combine the two. Without motion between the acquisitions (no ``info["minus_affine"]``) the
    image is returned as it is. The move interpolates the PE- data a second time, so use it for
    comparison, not as the corrected image."""
    A = (info or {}).get("minus_affine")
    if img_minus is None or A is None:
        return img_minus
    img = np.asarray(img_minus)
    A = np.asarray(A, np.float64)
    voxel_sizes = _float_voxel_sizes(voxel_sizes)
    if img.ndim == 3:
        return _apply_world_affine(img, A, img.shape, voxel_sizes, order=3).astype(img.dtype, copy=False)
    return np.stack([_apply_world_affine(img[..., k], A, img.shape[:3], voxel_sizes, order=3)
                     for k in range(img.shape[-1])], axis=-1).astype(img.dtype, copy=False)


def _rigid_size(A):
    """(translation in mm, rotation in degrees) of a world rigid transform."""
    t = float(np.linalg.norm(A[:3, 3]))
    cos_t = np.clip((np.trace(A[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)
    return t, float(np.degrees(np.arccos(cos_t)))


@_with_thread_context
def estimate_arm_alignment_joint(a_raw, b_raw, pe_axis=0, voxel_sizes=None,
                                 tol_mm=0.3, tol_deg=0.15, momentum=_DEFAULT,
                                 verbose=False, device="cpu"):
    """Stage 0: the rigid transform that brings the PE- image onto the PE+ image, estimated
    together with a smooth field.

    Registering the two raw images cannot tell motion from distortion, because the distortion
    itself pulls them apart. Here the five motion parameters (three rotations and the two shifts
    across PE; a shift along PE is the same as a constant added to the field, so it is fixed at
    zero) are optimised together with the field, on the two coarse levels of Stage 4 and
    starting from a zero field. At those levels the field is smooth and cannot imitate the
    motion, so what still differs between the corrected images reveals it.

    Returns
    -------
    A : 4x4 world transform that moves the PE- image onto the PE+ image's grid (the aligned
        image is ``b(A x)``), or ``None`` if the motion found is below the tolerances.
    diag : dict with the translation and rotation found.
    """
    if voxel_sizes is None:
        voxel_sizes = [1.25, 1.25, 1.25]
    voxel_sizes = _float_voxel_sizes(voxel_sizes)
    if momentum is _DEFAULT:
        momentum = STAGE0_MOMENTUM
    pe = pe_axis % a_raw.ndim
    a = np.clip(np.asarray(a_raw, np.float64), 0.0, None)
    b = np.clip(np.asarray(b_raw, np.float64), 0.0, None)
    c_head = np.argwhere(_head_mask(a)).mean(0) * np.asarray(voxel_sizes, float)
    _, info = fluid_refine(a, b, np.zeros_like(a), pe, voxel_sizes, schedule=FLUID_SCHEDULE[:2],
                           verbose=verbose, joint_motion={"centre": c_head}, momentum=momentum,
                           device=device, project=False)
    A = np.asarray(info["joint_A"], np.float64)
    tot_mm, tot_deg = _rigid_size(A)
    diag = {"steps": [{"trans_mm": tot_mm, "rot_deg": tot_deg}], "total_trans_mm": tot_mm,
            "total_rot_deg": tot_deg, "affine": A.tolist(), "method": "joint"}
    if tot_mm < tol_mm and tot_deg < tol_deg:
        diag["affine"] = None
        return None, diag
    return A, diag


# ============================================================================
# Stage 1: inter-arm gain
# ============================================================================

def _block_mean(vol, ds):
    """Block-average by an integer factor (a remainder at the far faces is cropped)."""
    if ds <= 1:
        return vol
    sh = [(s // ds) * ds for s in vol.shape[:3]]
    v = vol[:sh[0], :sh[1], :sh[2]]
    return v.reshape(sh[0] // ds, ds, sh[1] // ds, ds, sh[2] // ds, ds).mean(axis=(1, 3, 5))


def _smooth_log_ratio(ca, cb, voxel_sizes, fwhm_mm):
    """Head-masked, normalised-convolution smoothing of log(ca/cb), tapered to 0 outside."""
    from scipy.ndimage import binary_erosion
    m = binary_erosion(_head_mask(0.5 * (ca + cb)), iterations=3)
    sig = [fwhm_mm / math.sqrt(8 * math.log(2)) / float(v) for v in voxel_sizes]
    plus = np.where(m, np.log(np.maximum(ca, 1e-6) / np.maximum(cb, 1e-6)), 0.0)
    den = gaussian_filter(m.astype(np.float64), sig)
    g = gaussian_filter(plus, sig) / np.maximum(den, 1e-3)
    return g * np.clip(den / 0.2, 0.0, 1.0)


@_with_thread_context
def estimate_arm_gain(a_raw, b_raw, pe_axis=0, voxel_sizes=None, fwhm_mm=24.0,
                      downsample=2, device="cpu", tau_charb=1.5, denoise_every=10,
                      stage4_momentum=_DEFAULT):
    """Stage 1: the smooth intensity ratio between the PE+ and PE- images, as log(g+/g-).

    The two images are separate acquisitions, so their coil sensitivity profiles (receive and,
    at 7 T, transmit) differ smoothly with head position. Stage 2 scales every PE line to the
    same sum and would read an intensity gradient along PE as a slowly growing displacement.
    Within one line the two cannot be told apart. A smoothed, refined correction does not
    reproduce that displacement, though, and the smooth ratio of the pair it corrects recovers
    the gain (r ~ 0.9 against the ratio of TOPUP-corrected pairs at 7 T). That correction
    (Stages 2-5) is run once on block-averaged images: the gain is far smoother than the grid,
    and this costs a fraction of the full-resolution run.

    ``tau_charb``, ``denoise_every``, ``stage4_momentum``: as in sucor(), for that inner
    correction (its Stage 4 patience is the default).
    """
    from scipy.ndimage import zoom
    if TUNE["gain_fwhm"] is not None:
        fwhm_mm = TUNE["gain_fwhm"]
    if voxel_sizes is None:
        voxel_sizes = [1.25, 1.25, 1.25]
    voxel_sizes = _float_voxel_sizes(voxel_sizes)
    device = resolve_device(device)
    pe = pe_axis % a_raw.ndim
    ds = max(1, int(downsample))
    a_ds, b_ds = _block_mean(a_raw, ds), _block_mean(b_raw, ds)
    vox_ds = [float(v) * ds for v in voxel_sizes]
    field, _ = _estimate_field(np.asarray(a_ds, np.float64), np.asarray(b_ds, np.float64), pe, vox_ds,
                               tau_charb=tau_charb, denoise_every=denoise_every, refine=True,
                               momentum=stage4_momentum, patience=None, device=device, verbose=False)
    n = a_ds.shape[pe]
    edges = np.arange(n + 1, dtype=np.float64) - 0.5
    ca, cb = _apply_field_to_4d(a_ds, b_ds, field, pe, n, edges, device=device)
    g = _smooth_log_ratio(np.asarray(ca, np.float64), np.asarray(cb, np.float64),
                          vox_ds, fwhm_mm)
    if ds > 1:
        g = zoom(g, [n / m for n, m in zip(a_raw.shape, g.shape, strict=True)], order=1,
                 mode="nearest")
    head = _head_mask(a_raw + b_raw)
    return g, {"rms_log_gain": float(np.sqrt(np.mean(g[head] ** 2))),
               "fwhm_mm": fwhm_mm, "downsample": ds}


# ============================================================================
# Stage 5: apply the field
# ============================================================================

def compute_jacobian_map(field_pe_last, n):
    """Jacobian J = 1 + du/dPE of the PE+ image's resampling, per voxel.

    Uses the same voxel edges as ``_pullback_batch``: ``J_i = (e_{i+1} + u_edge_{i+1}) - (e_i +
    u_edge_i)``. Values <= 0 mark folding; the PE- image's Jacobian is ``2 - J``.
    """
    u_edges = _edges_from_field(field_pe_last.reshape(-1, n), n)
    return (1.0 + np.diff(u_edges, axis=1)).reshape(*field_pe_last.shape[:-1], n)


def _inverse_mapped_width(mapped_edges, n):
    """1 / width of every voxel after its two edges are mapped (and kept inside the field of
    view), and 0 where that width is zero. Multiplying a sum-conserving resampling by it removes
    the Jacobian factor: each output voxel is then the mean of the signal over the interval it
    is drawn from, in place of the sum."""
    width = np.abs(np.diff(np.clip(mapped_edges, -0.5, n - 0.5), axis=1))
    return np.divide(1.0, width, out=np.zeros_like(width), where=width > 1e-9)


def _apply_weights_to_volume(vol, pe_axis, n, weights, out_dtype, resample="linear",
                             inverse_width=None):
    """Resample one 3-D volume along PE with precomputed ``weights`` (the image's
    ``_linear_weights``, or ``_cubic_weights`` for ``resample="cubic"``). Computed in float64
    and returned in ``out_dtype``. ``inverse_width`` (``_inverse_mapped_width``): if given, the
    result is multiplied by it, which leaves out the Jacobian factor.
    """
    a = np.ascontiguousarray(np.moveaxis(vol, pe_axis, -1), dtype=np.float64)
    pullback = _pullback_batch_cubic if resample == "cubic" else _pullback_batch
    c_lines = pullback(a.reshape(-1, n), None, weights)
    if inverse_width is not None:
        c_lines *= inverse_width
    out = np.moveaxis(c_lines.reshape(a.shape), -1, pe_axis)
    if np.issubdtype(out_dtype, np.integer):
        info = np.iinfo(out_dtype)
        out = np.clip(np.rint(out), info.min, info.max)
    return out.astype(out_dtype, copy=False)


def _apply_field_torch(vol_full, pe_axis, sign, n, u_edges_lines, device,
                       jacobian_modulation=True):
    """The linear CDF pullback through the field, for every volume of a 3-D or 4-D array on
    CUDA. The indices and weights are computed once for the field, and the volumes go through in
    chunks sized to the free GPU memory. Equal to the CPU result to float64 rounding.
    ``jacobian_modulation=False`` divides by the mapped voxel width (``_inverse_mapped_width``)."""
    dev = torch.device(device)
    out_dtype = vol_full.dtype
    v4 = vol_full if vol_full.ndim == 4 else vol_full[..., None]
    nv = v4.shape[-1]
    edges = torch.arange(n + 1, dtype=torch.float64, device=dev) - 0.5
    me = torch.clamp(edges[None] + sign * torch.as_tensor(u_edges_lines, dtype=torch.float64, device=dev),
                     float(edges[0]), float(edges[-1]))
    idx_r = torch.searchsorted(edges, me.reshape(-1), right=True).reshape(me.shape).clamp_(1, n)
    idx_l = idx_r - 1
    w = (me - edges[idx_l]) / torch.clamp(edges[idx_r] - edges[idx_l], min=1e-12)
    N = me.shape[0]
    inverse_width = None
    if not jacobian_modulation:
        width = torch.abs(me[:, 1:] - me[:, :-1])
        inverse_width = torch.where(width > 1e-9, 1.0 / width.clamp(min=1e-9),
                                    torch.zeros_like(width))
    shp = np.moveaxis(v4[..., 0], pe_axis, -1).shape
    free = torch.cuda.mem_get_info(dev)[0] if dev.type == "cuda" else 2 * 1024 ** 3
    chunk = max(1, min(nv, 16, int(0.5 * free / (N * (n + 1) * 8 * 6))))
    out = np.empty(v4.shape, dtype=out_dtype)
    t_dtype = torch.from_numpy(np.empty(0, dtype=out_dtype)).dtype
    for s0 in range(0, nv, chunk):
        blk = np.ascontiguousarray(np.moveaxis(np.moveaxis(v4[..., s0:s0 + chunk], -1, 0), 1 + pe_axis, -1))
        a = torch.as_tensor(blk, device=dev).to(torch.float64).clamp_(min=0.0).reshape(-1, N, n)
        cdf = torch.zeros(a.shape[0], N, n + 1, dtype=torch.float64, device=dev)
        torch.cumsum(a, dim=2, out=cdf[:, :, 1:])
        del a
        c_l = torch.gather(cdf, 2, idx_l[None].expand(cdf.shape[0], -1, -1))
        c_r = torch.gather(cdf, 2, idx_r[None].expand(cdf.shape[0], -1, -1))
        del cdf
        cm = c_l + w * (c_r - c_l)
        res = torch.abs(cm[:, :, 1:] - cm[:, :, :-1])
        if inverse_width is not None:
            res *= inverse_width
        if np.issubdtype(out_dtype, np.integer):
            info = np.iinfo(out_dtype)
            res = torch.round(res).clamp_(info.min, info.max)
        res = res.to(t_dtype).reshape((-1,) + shp).cpu().numpy()      # cast on the device: half the transfer
        out[..., s0:s0 + chunk] = np.moveaxis(np.moveaxis(res, -1, 1 + pe_axis), 0, -1)
    return out if vol_full.ndim == 4 else out[..., 0]


def _plan_workers(n_voxels_3d, vol_dtype, n_total_vols, max_workers=8,
                  mem_buffer=0.3):
    """Choose a thread count whose memory use fits in what is available.

    Each thread needs about 4 x nvox x 8 bytes (float64 volume, its lines, their CDF, the output
    volume). The fixed part (the 4-D input and output arrays, the system) is estimated
    separately.
    """
    avail_gb = _available_memory_gb()
    fixed_gb = (n_voxels_3d * n_total_vols
                * np.dtype(vol_dtype).itemsize) / (1024 ** 3) * 2  # in + out
    per_worker_gb = (n_voxels_3d * 8 * 4) / (1024 ** 3)
    budget_gb = max(0.5, (avail_gb - fixed_gb) * (1.0 - mem_buffer))
    n_by_mem = max(1, int(budget_gb // max(per_worker_gb, 1e-6)))
    # An explicit --n-cpus lifts the default cap; memory still bounds the count.
    n_cpu = cpu_budget()
    cap = n_cpu if _requested_cpus() else min(max_workers, n_cpu)
    return min(cap, n_by_mem), avail_gb, per_worker_gb


def _apply_field_to_4d(plus_full, minus_full, field_pe_last, pe_axis, n, edges,
                       verbose=False, resample="linear", device=None, jacobian_modulation=True):
    """Apply one 3-D field to every volume of the PE+ and PE- series.

    The output dtype matches the input. Volumes are processed in parallel threads, and the
    number of threads is chosen from the available memory. On CUDA (``device``) the linear
    resampler runs on the GPU.

    Either ``plus_full`` or ``minus_full`` may be ``None`` (fMRI acquired in one PE direction); the
    corresponding output is then ``None``. ``jacobian_modulation``: see ``sucor()``.
    """
    from concurrent.futures import ThreadPoolExecutor

    u_edges = _edges_from_field(field_pe_last.reshape(-1, n), n)

    n_total = sum(side.shape[-1] if side.ndim == 4 else 1
                  for side in (plus_full, minus_full) if side is not None)

    def _correct_series(vol_full, sign, tag):
        if vol_full is None:
            return None
        if device is not None and torch.device(device).type == "cuda" and resample == "linear":
            return _apply_field_torch(vol_full, pe_axis, sign, n, u_edges, device,
                                      jacobian_modulation)
        out_dtype = vol_full.dtype
        # sign = +1 for PE+, -1 for PE-; one set of weights for all volumes
        mapping = edges[None, :] + sign * u_edges
        weights = (_cubic_weights if resample == "cubic" else _linear_weights)(mapping, n)
        inverse_width = None if jacobian_modulation else _inverse_mapped_width(mapping, n)
        if vol_full.ndim == 3:
            return _apply_weights_to_volume(vol_full, pe_axis, n, weights, out_dtype, resample,
                                            inverse_width)
        n_vols = vol_full.shape[-1]
        nvox3d = int(np.prod(vol_full.shape[:-1]))
        n_workers, avail, per = _plan_workers(nvox3d, vol_full.dtype, n_total)
        if verbose:
            print(f"    {tag}: {n_vols} volumes, {n_workers} parallel "
                  f"(avail={avail:.1f} GB, ~{per * 1024:.0f} MB/worker)")

        out = np.empty(vol_full.shape, dtype=out_dtype)

        def _correct_volume(v):
            out[..., v] = _apply_weights_to_volume(vol_full[..., v], pe_axis, n, weights,
                                                   out_dtype, resample, inverse_width)

        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            for start in range(0, n_vols, n_workers):      # a batch finishes before the next starts
                stop = min(start + n_workers, n_vols)
                list(ex.map(_correct_volume, range(start, stop)))
                if verbose:
                    print(f"    {tag}: {stop}/{n_vols}")
        return out

    return _correct_series(plus_full, +1, "PE+"), _correct_series(minus_full, -1, "PE-")


# ============================================================================
# The pipeline
# ============================================================================

def _estimate_field(a_est, b_est, pe, voxel_sizes, *, tau_charb, denoise_every, refine,
                    momentum, patience, device, verbose):
    """Stages 2-4 on a pair that is already aligned and matched in intensity (float64, original
    orientation).

    Called by sucor() and, on block-averaged images, by Stage 1 (``estimate_arm_gain``).
    ``momentum``, ``patience``: Stage 4's optimiser (see ``fluid_refine``); Stage 4 ends by
    removing folds. Returns (field with PE as the last axis, float64; Stage 4's diagnostics or
    None)."""
    a = np.clip(np.moveaxis(a_est, pe, -1), 0.0, None)
    b = np.clip(np.moveaxis(b_est, pe, -1), 0.0, None)
    n = a.shape[-1]
    edges = np.arange(n + 1, dtype=np.float64) - 0.5

    if verbose:
        print("Stage 2: column-wise OT …")
    t0 = time.time()
    field0_lines, _, valid = compute_column_ot(a.reshape(-1, n), b.reshape(-1, n), n, edges)
    field0 = field0_lines.reshape(a.shape)
    valid_field = np.broadcast_to(valid.reshape(a.shape[:-1])[..., None], field0.shape).copy()
    if verbose:
        print(f"  {time.time()-t0:.1f}s")

    # Stage 3: smooth the transport field while keeping its sharp edges at air-tissue
    # boundaries. Lines without a transport estimate are filled from their neighbours.
    if verbose:
        print("Stage 3: Charbonnier regularisation …")
    t0 = time.time()
    field = fast_charbonnier(
        field0, valid_field, init_field=field0,
        tau=tau_charb, n_artur=TUNE["s3_artur"], cg_maxiter=20, verbose=verbose,
        device=_float64_device(device),
    )
    if verbose:
        print(f"  {time.time()-t0:.1f}s")

    # Stage 4: fluid refinement
    info = None
    if refine:
        if verbose:
            print("Stage 4: fluid refinement …")
        field_refined, info = fluid_refine(
            np.moveaxis(a, -1, pe), np.moveaxis(b, -1, pe), np.moveaxis(field, -1, pe),
            pe, voxel_sizes, device=device, verbose=verbose, denoise_every=denoise_every,
            momentum=momentum, patience=patience,
        )
        field = np.moveaxis(field_refined.astype(np.float64), pe, -1)
    return field, info


@_with_thread_context                                         # the CPU parts run on any device
def sucor(img_plus, img_minus, pe_axis=0, *, voxel_sizes=None, device="cpu", verbose=True,
          b0_index=0, apply_plus=None, apply_minus=None, field_scale=1.0,
          align_arms=True, harmonize_gain=True, refine=True, resample="linear",
          jacobian_modulation=True, tau_charb=1.5, denoise_every=10, stage4_momentum=_DEFAULT,
          stage4_patience=None, info_out=None):
    """Correct a pair of images acquired with opposite phase-encoding (PE) directions.

    The field is estimated from one b0 pair (in fMRI, a spin-echo fieldmap pair) and then
    applied to the data.

    Parameters
    ----------
    img_plus, img_minus : 3-D or 4-D arrays
        The two acquisitions, with opposite PE directions, used to estimate the field. In dMRI
        pass the DWI pair; in fMRI pass the spin-echo fieldmap pair. One may be 4-D and the
        other 3-D (a diffusion series and a single b0 with the opposite PE direction).
    pe_axis : int
        Phase-encoding axis (default 0).
    voxel_sizes : (vx, vy, vz) in mm
        Give it: without it 1.25 mm is assumed.
    device : "cpu" (default), "cuda", "mps" or "auto"
        "auto" picks CUDA if there is one, else Apple MPS, else the CPU. Stages 0 and 4 run on
        the device. Stage 3 needs float64 and stays on the CPU with MPS, which has none; Stage 2
        runs on the CPU, Stage 5 on the CPU or CUDA. On the CPU the field does not depend on the
        thread count. On a GPU it is close to the CPU's but not identical: rounding differences
        grow over the iterations.
    verbose : bool
        Print the stages and their times.
    b0_index : int
        Which volume of 4-D inputs the field is estimated from (default 0).
    apply_plus, apply_minus : arrays, optional
        Data to correct in place of ``img_plus``/``img_minus``. If either is given, the field is
        applied to these. Either may be ``None``: for fMRI acquired in one PE direction, pass
        the BOLD series as the one that matches its PE direction.
    field_scale : float
        Multiply the final field by this before applying it (default 1.0). The displacement in
        voxels is proportional to the EPI TotalReadoutTime, so set this to the apply/estimate
        readout ratio when the field is estimated on one acquisition and applied to another with
        a different readout time.
    align_arms : bool
        Stage 0 (default True): estimate and remove the head motion between the two acquisitions
        before estimating the field (``estimate_arm_alignment_joint``). The field moves the two
        images in opposite directions and cannot represent motion, which would otherwise be
        mistaken for field.
    harmonize_gain : bool
        Stage 1 (default True): estimate the smooth intensity ratio between the two images
        (``estimate_arm_gain``) and remove it before estimating the field. The matched images
        are only used to estimate the field; the field is applied to the original data.
    refine : bool
        Run Stage 4 (default True). False returns Stage 3's field.
    resample : "linear" (default) or "cubic"
        How Stage 5 resamples each PE line. Both keep the line's sum and give non-negative
        output; "cubic" (``_pullback_batch_cubic``) is sharper.
    jacobian_modulation : bool
        Stage 5 (default True): keep the sum of every PE line, so signal that the distortion
        piled up or spread out is redistributed. That is right for spin-echo EPI (the b0 pair,
        diffusion series, spin-echo fieldmaps). Pass False for gradient-echo data such as BOLD:
        there the signal of a voxel also depends on T2* dephasing within it, so the sum is not
        conserved. Each output voxel is then the mean of the signal over the interval it is
        drawn from, with no Jacobian factor.
    tau_charb : float
        Stage 3's edge threshold, in units of the field's estimated noise across PE (default
        1.5).
    denoise_every : int
        Stage 4 denoises the field every this many steps (default 10). Smaller gives a smoother
        field but can smooth too much; larger leaves mostly the Gaussian smoothing of each step.
    stage4_momentum : float in [0, 1)
        Momentum of Stage 4's optimiser (default ``STAGE4_MOMENTUM``, 0.95; see
        ``_run_stage4_level``).
        Stage 1's inner correction uses the same value.
    stage4_patience : int
        A Stage 4 level stops after this many steps without progress (default
        ``STAGE4_PATIENCE``, 15). Stage 1's inner correction uses the default.
    info_out : dict, optional
        Filled with diagnostics:
        - ``arm_alignment``: the motion Stage 0 found. Its ``affine`` is None when the motion
          was below the tolerances and was not removed.
        - ``arm_gain``: Stage 1.
        - ``stage4``: per-level ``iters`` and ``ssd``; ``fold_lines``, the number of PE lines
          changed when folds were removed at the end of Stage 4; ``s``, seconds.
        - ``fold_lines`` (only with ``field_scale != 1`` or ``refine=False``): PE lines changed
          when folds were removed from the rescaled or unrefined field.
        - when Stage 0 removed motion: ``minus_affine``, ``field_minus``, ``fold_minus_pct_raw``
          and ``fold_minus_lines`` (see Returns).

    The field never folds either image: |du/dPE| <= 1 - FOLD_EPS. This is enforced
    (``_remove_folds``) at the end of Stage 4, again after ``field_scale``, and after the
    field is moved onto the PE- image's grid.

    Returns
    -------
    corrected_plus, corrected_minus : arrays with the dimensions of the input
        Either is ``None`` if its ``apply_*`` was ``None``. Each is on the grid of its own
        acquisition. When Stage 0 removed motion, ``corrected_minus`` is the PE- data corrected
        with the field moved onto that image's grid (``info_out["field_minus"]``); it is not
        moved onto the PE+ grid. ``info_out["minus_affine"]`` is the rigid transform between the
        two grids, and ``minus_to_plus(corrected_minus, info_out, voxel_sizes)`` applies it.
        ``fold_minus_pct_raw`` is the percentage of voxels of ``field_minus`` that were folded
        before the folds were removed, and ``fold_minus_lines`` the number of PE lines changed
        in removing them. ``apply_minus`` gets the field of the PE+ grid.
    field : 3-D array
        Displacement field in voxels, on the PE+ grid, original orientation.
    jacobian : 3-D array
        1 + du/dPE for the PE+ image, original orientation. Values <= 0 mark folding.
    """
    if resample not in ("linear", "cubic"):
        raise ValueError(f"resample must be 'linear' or 'cubic', not {resample!r}")
    if stage4_momentum is _DEFAULT:
        stage4_momentum = STAGE4_MOMENTUM
    if stage4_momentum is None or not 0.0 <= stage4_momentum < 1.0:
        raise ValueError(f"stage4_momentum must be in [0, 1), not {stage4_momentum!r}")
    _reject_unknown_tune_keys()
    device = resolve_device(device)                # "auto": CUDA, else MPS, else CPU
    t_total = time.time()
    if voxel_sizes is None:
        voxel_sizes = [1.25, 1.25, 1.25]
    voxel_sizes = _float_voxel_sizes(voxel_sizes)

    # The inputs keep their dtype and the outputs match it; only the b0 volumes are converted to
    # float64, for estimating the field.
    a_full = np.asarray(img_plus)
    b_full = np.asarray(img_minus)
    a_raw = (a_full[..., b0_index] if a_full.ndim == 4 else a_full).astype(np.float64)
    b_raw = (b_full[..., b0_index] if b_full.ndim == 4 else b_full).astype(np.float64)
    pe = pe_axis % a_raw.ndim
    n = a_raw.shape[pe]
    edges = np.arange(n + 1, dtype=np.float64) - 0.5

    # Stage 0: remove the head motion between the two images, which the later stages would
    # mistake for field. ``b_est`` is the PE- image on the PE+ grid, used only to estimate the
    # field.
    A_align = None
    a_est, b_est = a_raw, b_raw
    if align_arms:
        if verbose:
            print("Stage 0: inter-arm alignment …")
        t0 = time.time()
        A_align, align_diag = estimate_arm_alignment_joint(
            a_raw, b_raw, pe_axis=pe, voxel_sizes=voxel_sizes, verbose=verbose, device=device)
        if info_out is not None:
            info_out["arm_alignment"] = align_diag
        if A_align is not None:
            b_est = _apply_world_affine(b_raw, A_align, a_raw.shape, voxel_sizes).astype(np.float64)
        if verbose:
            print(f"  {align_diag['total_trans_mm']:.2f} mm / "
                  f"{align_diag['total_rot_deg']:.2f} deg "
                  f"{'removed' if A_align is not None else 'found, below tolerance'} "
                  f"({time.time()-t0:.1f}s)")

    # Stage 1: remove the smooth intensity difference between the two images.
    if harmonize_gain:
        if verbose:
            print("Stage 1: inter-arm gain …")
        t0 = time.time()
        log_gain, gain_diag = estimate_arm_gain(
            a_est, b_est, pe_axis=pe, voxel_sizes=voxel_sizes, device=device,
            tau_charb=tau_charb, denoise_every=denoise_every, stage4_momentum=stage4_momentum)
        if info_out is not None:
            info_out["arm_gain"] = gain_diag
        if verbose:
            print(f"  rms log-gain {gain_diag['rms_log_gain']:.3f} "
                  f"({time.time()-t0:.1f}s)")
        a_est = a_est * np.exp(-0.5 * log_gain)
        b_est = b_est * np.exp(0.5 * log_gain)

    # Stages 2-4: the field, PE last.
    field, s4 = _estimate_field(a_est, b_est, pe, voxel_sizes, tau_charb=tau_charb,
                                denoise_every=denoise_every, refine=refine,
                                momentum=stage4_momentum, patience=stage4_patience,
                                device=device, verbose=verbose)
    if s4 is not None and info_out is not None:
        info_out["stage4"] = {"iters": [lv["nit"] for lv in s4["levels"]],
                              "ssd": [lv["ssd"] for lv in s4["levels"]],
                              "fold_lines": s4["fold_lines"],
                              "s": s4["total_time"]}

    # Rescale the field for a different readout time, before it is applied: the displacement in
    # voxels is proportional to the EPI TotalReadoutTime. Stage 4 already ends by removing
    # folds; a rescaled field, or Stage 3's when Stage 4 is skipped, has them removed here.
    if field_scale != 1.0:
        field = field * field_scale
    if field_scale != 1.0 or not refine:
        field, k = _remove_folds(field, -1)
        if info_out is not None:
            info_out["fold_lines"] = k

    # The PE- image is corrected on its own grid: the field is moved there and applied along
    # that image's own PE lines. The returned image is then interpolated only once, and it is
    # displaced along the PE axis it was acquired with.
    field_minus = field
    if A_align is not None:
        fm = _field_in_moving_frame(np.moveaxis(field, -1, pe), A_align, voxel_sizes)
        if info_out is not None:
            jm = compute_jacobian_map(np.moveaxis(fm, pe, -1), n)
            info_out["fold_minus_pct_raw"] = 100.0 * float(((jm <= 0) | (jm >= 2)).mean())
        fm, k_minus = _remove_folds(fm, pe)    # resampling in the rotated frame can refold
        fm = np.ascontiguousarray(fm)
        field_minus = np.moveaxis(fm, pe, -1)
        if info_out is not None:
            info_out["fold_minus_lines"] = k_minus
            info_out["field_minus"] = fm
            info_out["minus_affine"] = A_align.tolist()

    # Stage 5: apply the field to all volumes
    use_override = apply_plus is not None or apply_minus is not None
    if use_override:
        tgt_plus = np.asarray(apply_plus) if apply_plus is not None else None
        tgt_minus = np.asarray(apply_minus) if apply_minus is not None else None
    else:
        tgt_plus, tgt_minus = a_full, b_full

    if verbose:
        nv = [0 if x is None else (x.shape[-1] if x.ndim == 4 else 1) for x in (tgt_plus, tgt_minus)]
        print(f"Stage 5: CDF pullback{'' if jacobian_modulation else ' without the Jacobian factor'} "
              f"(PE+: {nv[0]} vol{'s' if nv[0] != 1 else ''}, "
              f"PE-: {nv[1]} vol{'s' if nv[1] != 1 else ''}) …")
    t0 = time.time()
    apply_kw = {"verbose": verbose, "resample": resample, "device": device,
                "jacobian_modulation": jacobian_modulation}
    if use_override or field_minus is field:
        corrected_plus, corrected_minus = _apply_field_to_4d(tgt_plus, tgt_minus, field, pe, n, edges, **apply_kw)
    else:
        corrected_plus, _ = _apply_field_to_4d(tgt_plus, None, field, pe, n, edges, **apply_kw)
        _, corrected_minus = _apply_field_to_4d(None, tgt_minus, field_minus, pe, n, edges, **apply_kw)
    jacobian_pe_last = compute_jacobian_map(field, n)
    if verbose:
        n_fold = int((jacobian_pe_last <= 0).sum())
        pct_fold = 100.0 * n_fold / jacobian_pe_last.size
        print(f"  {time.time()-t0:.1f}s")
        print(f"  Jacobian: min={jacobian_pe_last.min():.2f}, "
              f"max={jacobian_pe_last.max():.2f}, "
              f"folded={pct_fold:.3f}% ({n_fold} voxels)")
        print(f"Total: {time.time()-t_total:.1f}s")

    return corrected_plus, corrected_minus, np.moveaxis(field, -1, pe), np.moveaxis(jacobian_pe_last, -1, pe)


# ============================================================================
# Several pairs at once
# ============================================================================

def _batch_worker_init(n_threads, config, env):
    """Worker initializer of ``sucor_batch``: this worker's share of the CPUs, the parent's
    constants (a spawned worker imports the module afresh)."""
    os.environ.update(env)
    set_config(config)
    configure_threads(n_threads)


def _batch_run_one(job):
    """Run ``sucor()`` on one pair of ``sucor_batch`` in a worker process."""
    args, kw = job
    info = {} if kw.pop("_info", False) else None
    out = sucor(*args, info_out=info, **kw)
    return out if info is None else out + (info,)


def sucor_batch(pairs, jobs=None, return_info=False, **kw):
    """Run ``sucor()`` on several pairs, in worker processes that share the CPUs (and the GPU).

    pairs : sequence of (img_plus, img_minus), or of dicts of ``sucor()`` arguments (merged over
        ``kw``).
    jobs : number of worker processes. Default: as many as fit, with about four threads each
        (more threads per worker gain little), limited by the CPUs this process may use and by
        the free memory. The CPUs are divided equally between the workers.

    Returns the list of ``sucor()`` results in order (with the diagnostics dict appended to each
    when ``return_info``).

    The workers are spawned, so the calling script needs the usual ``if __name__ ==
    "__main__":`` guard, and this module must be importable by name in the workers."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    jobs_in = []
    for p in pairs:
        if isinstance(p, dict):
            k = dict(kw, **p)
            a = (k.pop("img_plus"), k.pop("img_minus"))
        else:
            a, k = tuple(p), dict(kw)
        k.setdefault("verbose", False)
        k["_info"] = bool(return_info)
        jobs_in.append((a, k))
    if not jobs_in:
        return []
    budget = _THREADS_SET.get("requested") or cpu_budget()
    if jobs is None:
        vox = max(int(np.prod(np.shape(a[0])[:3])) for a, _ in jobs_in)
        per_gb = 0.7 + vox * 4.5e-7                # measured peak: 2.3 GB at 3.7 M voxels, 3.7 GB at 9.9 M
        jobs = max(1, min(len(jobs_in), budget // 4 or 1, int(_available_memory_gb() * 0.7 / per_gb) or 1))
    jobs = max(1, min(int(jobs), len(jobs_in), 61 if os.name == "nt" else 10 ** 6))   # Windows' pool limit
    if jobs == 1:
        return [_batch_run_one(j) for j in jobs_in]
    n_thr = max(1, budget // jobs)
    env = {v: str(n_thr) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
    with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn"),
                             initializer=_batch_worker_init,
                             initargs=(n_thr, get_config(), env)) as ex:
        return list(ex.map(_batch_run_one, jobs_in))


# ============================================================================
# Command line
# ============================================================================

# Rescaling the field for readout time. The displacement in voxels is proportional to the EPI
# TotalReadoutTime. When the field is estimated on one acquisition (the --plus/--minus pair) and
# applied to another with a different readout time (a BOLD series), it is multiplied by
# apply/estimate first. The functions below work out that factor and its errors; sucor() only
# receives the final number.

def _sidecar_path(nifti_path):
    """Path of the co-located BIDS JSON sidecar (.nii/.nii.gz -> .json)."""
    for ext in (".nii.gz", ".nii"):
        if nifti_path.endswith(ext):
            return nifti_path[: -len(ext)] + ".json"
    return nifti_path + ".json"


def _sidecar_readout(nifti_path):
    """TotalReadoutTime (seconds) from the BIDS JSON sidecar of ``nifti_path``, or None
    if there is no usable value."""
    if nifti_path is None:
        return None
    try:
        with open(_sidecar_path(nifti_path), encoding="utf-8") as f:
            return float(json.load(f)["TotalReadoutTime"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _sidecar_pe_direction(nifti_path):
    """PhaseEncodingDirection ("i", "j-", ...) from the BIDS JSON sidecar of ``nifti_path``, or
    None if there is no usable value."""
    if nifti_path is None:
        return None
    try:
        with open(_sidecar_path(nifti_path), encoding="utf-8") as f:
            direction = json.load(f)["PhaseEncodingDirection"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return direction if direction in ("i", "j", "k", "i-", "j-", "k-") else None


def _cli_pe_axis(pe_axis, bold_pe, plus, minus, bold=None):
    """The PE axis of a command-line run and, with ``bold``, which of the pair has the BOLD
    series' PE direction. Each is its option if given, else read from PhaseEncodingDirection
    in the BIDS JSON sidecars ("i", "j", "k" are the array axes 0, 1, 2; a trailing "-" is the
    opposite direction). Without a sidecar the axis is 0 and the BOLD direction is that of
    ``plus``.

    An option always wins: a sidecar that contradicts it only adds a warning, because headers
    can be wrong. Sidecars that contradict each other raise ValueError when the option that
    would settle it is missing.
    Returns (axis, "plus" or "minus", where each came from, warnings)."""
    d_plus, d_minus, d_bold = (_sidecar_pe_direction(p) for p in (plus, minus, bold))
    warnings = []
    problem = None
    if d_plus and d_minus:
        if d_plus[0] != d_minus[0]:
            problem = f"the sidecars give different PE axes: --plus {d_plus}, --minus {d_minus}"
        elif d_plus == d_minus:
            problem = (f"the sidecars give the same PE direction ({d_plus}) for --plus and "
                       f"--minus; the pair must have opposite directions")
    known = d_plus or d_minus
    if d_bold and known and d_bold[0] != known[0] and problem is None:
        problem = f"the BOLD sidecar's PE axis ({d_bold}) is not that of the pair ({known})"
    if problem:
        if pe_axis is None:
            raise ValueError(problem + ". Give --pe-axis to set the axis yourself.")
        warnings.append(problem + f"; using --pe-axis {pe_axis}")

    axis, axis_from = pe_axis, "--pe-axis"
    if pe_axis is None:
        axis, axis_from = ("ijk".index(known[0]), "sidecar") if known else (0, "default")
    elif known and not problem and pe_axis != "ijk".index(known[0]):
        warnings.append(f"--pe-axis {pe_axis} contradicts the sidecar's PhaseEncodingDirection "
                        f"{known} (axis {'ijk'.index(known[0])}); using --pe-axis {pe_axis}")

    side, side_from = bold_pe, "--bold-pe"
    if bold is not None:
        found = None
        if d_bold and not problem:
            if d_bold == d_plus or (d_minus and not d_plus and d_bold != d_minus):
                found = "plus"
            elif d_bold == d_minus or (d_plus and not d_minus and d_bold != d_plus):
                found = "minus"
        if bold_pe is None:
            side, side_from = (found, "sidecar") if found else ("plus", "default")
        elif found and found != bold_pe:
            warnings.append(f"--bold-pe {bold_pe} contradicts the sidecars, in which the BOLD "
                            f"series has the PE direction of --{found} ({d_bold}); using "
                            f"--bold-pe {bold_pe}")
    return axis, side or "plus", {"axis": axis_from, "bold_pe": side_from}, warnings


def _file_stem(path):
    """File name of an image without its directory and its .nii or .nii.gz ending."""
    name = os.path.basename(str(path))
    for ending in (".nii.gz", ".nii"):
        if name.endswith(ending):
            return name[:-len(ending)]
    return os.path.splitext(name)[0]


def _output_stems(plus, minus, bold=None, prefix=None):
    """Start of the output file names of a command-line run, as a dict with the keys "plus",
    "minus", "bold" (only with ``bold``) and "pair" (the field and the Jacobian).

    Without ``prefix`` every output is named after its input file, and the field and the
    Jacobian after the PE+ file (``plus``), whose grid they are on. With ``prefix`` the names are
    prefix_plus, prefix_minus, prefix_bold and prefix. Raises ValueError when two inputs have the
    same file name, because their outputs would overwrite each other."""
    if prefix:
        stems = {"plus": f"{prefix}_plus", "minus": f"{prefix}_minus", "pair": prefix}
        if bold is not None:
            stems["bold"] = f"{prefix}_bold"
        return stems
    stems = {"plus": _file_stem(plus), "minus": _file_stem(minus)}
    if bold is not None:
        stems["bold"] = _file_stem(bold)
    if len(set(stems.values())) < len(stems):
        raise ValueError("two input files have the same name, so their outputs would overwrite "
                         "each other: give --prefix")
    stems["pair"] = stems["plus"]
    return stems


def _cli_field_scale(mode, readout_estimate, readout_apply, plus, minus, bold):
    """The readout-time factor of a command-line run. Each of the two times is its option if given,
    else the first JSON sidecar with a TotalReadoutTime: --plus then --minus for the pair, and --bold
    (fmri) or --plus then --minus (dmri) for the data. If neither time is known the factor is 1.0; if
    only one is known, or a value is <= 0, a ValueError is raised. Returns (scale, None when the
    scale is 1.0, else the values and where they came from)."""
    def resolve(flag, *paths):
        if flag is not None:
            return float(flag), "flag"
        for p in paths:
            t = _sidecar_readout(p)
            if t is not None:
                return t, os.path.basename(_sidecar_path(p))
        return None, None
    t_est, src_est = resolve(readout_estimate, plus, minus)
    t_app, src_app = resolve(readout_apply, bold) if mode == "fmri" else resolve(readout_apply, plus, minus)
    if t_est is None and t_app is None:
        return 1.0, None
    if t_est is None or t_app is None:
        have, miss = ("apply", "estimate") if t_est is None else ("estimate", "apply")
        raise ValueError(
            f"readout time resolved for the {have} side but not the {miss} "
            f"side, so no rescale ratio can be formed. Supply --readout-{miss} "
            f"(or add a TotalReadoutTime sidecar for that input), or omit both "
            f"readout flags/sidecars to skip rescaling.")
    if t_est <= 0 or t_app <= 0:
        raise ValueError(f"readout times must be > 0 (got estimate={t_est}, apply={t_app}).")
    scale = t_app / t_est
    if scale == 1.0:
        return scale, None
    return scale, {"t_est": t_est, "src_est": src_est, "t_app": t_app, "src_app": src_app}


def main():
    ap = argparse.ArgumentParser(
        description="SuCor distortion correction for opposite-PE EPI pairs."
    )
    ap.add_argument("--mode", choices=["dmri", "fmri"], default="dmri",
                    help="dmri: estimate from DWI b0 pair and correct the "
                         "DWI pair. fmri: estimate from an SE fieldmap pair "
                         "and apply the field to a single-PE BOLD series.")
    ap.add_argument("--plus",
                    help="The PE+ image (blip-up; LR, AP or whichever direction your PE axis "
                         "has). dmri: the DWI series. fmri: the SE fieldmap.")
    ap.add_argument("--minus",
                    help="The PE- image (blip-down), acquired with the opposite direction.")
    ap.add_argument("--bold", help="fmri only: 4-D BOLD series to correct.")
    ap.add_argument("--bold-jacobian", action="store_true",
                    help="fmri only: keep the Jacobian factor when the BOLD series is "
                         "resampled, so the sum of every PE line is conserved. Off by "
                         "default: gradient-echo BOLD does not conserve signal (T2* dephasing "
                         "within a voxel). Use it for spin-echo BOLD.")
    ap.add_argument("--bold-pe", choices=["plus", "minus"], default=None,
                    help="fmri only: which of the fieldmap pair has the PE direction of the "
                         "BOLD series. Default: read from PhaseEncodingDirection in the BIDS "
                         "JSON sidecars, else plus.")
    ap.add_argument("--readout-estimate", type=float, default=None,
                    help="TotalReadoutTime (s) of the acquisition the field is "
                         "ESTIMATED from (the --plus/--minus pair). If omitted, read "
                         "from the --plus then --minus BIDS JSON sidecar. Only the "
                         "ratio apply/estimate is used, to rescale the field.")
    ap.add_argument("--readout-apply", type=float, default=None,
                    help="TotalReadoutTime (s) of the acquisition the field is "
                         "APPLIED to (--bold in fmri; the --plus/--minus series in "
                         "dmri). If omitted, read from that input's BIDS JSON "
                         "sidecar. Supplying neither readout keeps scale 1.0.")
    ap.add_argument("--pe-axis", type=int, default=None, choices=[0, 1, 2],
                    help="Array axis of the phase-encoding direction. Default: read from "
                         "PhaseEncodingDirection in the BIDS JSON sidecar next to --plus or "
                         "--minus (i, j, k are 0, 1, 2), else 0.")
    ap.add_argument("--tau-charb", type=float, default=1.5,
                    help="Charbonnier edge knee (in units of cross-PE column "
                         "noise); 1.5 is a sensible default.")
    ap.add_argument("--no-refine", action="store_true",
                    help="Skip fluid refinement stage")
    ap.add_argument("--no-align-arms", action="store_true",
                    help="skip Stage 0, the inter-arm rigid alignment. Stage 0 "
                         "removes subject motion between the two PE "
                         "acquisitions, which the shared-field model cannot "
                         "represent and the transport step would otherwise "
                         "absorb as spurious field.")
    ap.add_argument("--no-gain", action="store_true",
                    help="skip Stage 1, the inter-arm gain harmonisation "
                         "(smooth receive-profile difference between the two "
                         "PE acquisitions).")
    ap.add_argument("--denoise-every", type=int, default=10,
                    help="Apply the edge-aware field denoise every N fluid "
                         "steps (default 10; smaller=smoother field).")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-cpus", type=int, default=None, metavar="N",
                    help="CPUs to use for SuCor's parallel steps (eddy/motion "
                         "workers, 4-D field application). Default: every CPU "
                         "available to this process -- respects SLURM/taskset "
                         "affinity and container CPU limits, not just the "
                         "machine's core count. Also settable via SUCOR_N_CPUS.")
    ap.add_argument("--out-dir", default="results", help="Directory the outputs are written to.")
    ap.add_argument("--prefix",
                    help="Start of the output file names. By default every output is named "
                         "after its input file: <plus>_corrected, <minus>_corrected, "
                         "<bold>_corrected, and <plus>_field and <plus>_jacobian. With "
                         "--prefix P they are P_plus_corrected, P_minus_corrected, "
                         "P_bold_corrected, P_field and P_jacobian.")
    ap.add_argument("--eddy", action="store_true",
                    help="dmri: also run eddy-current+motion correction on the full "
                         "PE+ and PE- series, composed with the susceptibility field "
                         "(sucor_eddy.py; needs the dipy extra). Every volume is "
                         "registered to a Gaussian-process q-space prediction of "
                         "itself (rigid motion + low-order eddy field). The field is "
                         "then estimated from each arm's mean b0, and the PE- series "
                         "is moved onto the PE+ grid by the Stage 0 motion first.")
    ap.add_argument("--eddy-iters", type=int, default=2,
                    help="--eddy: outer iterations of the correction (default 2).")
    ap.add_argument("--bvals-plus", help="bvals for --plus (needed with --eddy)")
    ap.add_argument("--bvecs-plus", help="bvecs for --plus (needed with --eddy)")
    ap.add_argument("--bvals-minus", help="bvals for --minus (needed with --eddy)")
    ap.add_argument("--bvecs-minus", help="bvecs for --minus (needed with --eddy)")
    ap.add_argument("--config", metavar="FILE",
                    help="TOML or JSON file of settings. [options]: any option of this "
                         "command, by its long name with underscores (tau_charb = 2.0, "
                         "no_gain = true); an option given on the command line wins. "
                         "[constants] and [tune]: the method's constants (see --print-config).")
    ap.add_argument("--print-config", action="store_true",
                    help="print every setting in force as JSON (a valid --config file) and exit")
    pre, _ = ap.parse_known_args()
    if pre.config:
        try:
            options = set_config(pre.config)
        except (OSError, ValueError, KeyError) as e:
            ap.error(f"--config {pre.config}: {e.args[0] if isinstance(e, KeyError) else e}")
        actions = {a.dest: a for a in ap._actions if a.dest not in ("help", "config", "print_config")}
        for k, v in options.items():
            if k not in actions:
                ap.error(f"--config {pre.config}: unknown [options] name {k!r} (known: {sorted(actions)})")
            if actions[k].choices and v is not None and v not in actions[k].choices:
                ap.error(f"--config {pre.config}: {k} must be one of {list(actions[k].choices)}, not {v!r}")
        ap.set_defaults(**options)
    args = ap.parse_args()
    if args.print_config:
        options = {k: v for k, v in vars(args).items() if k not in ("config", "print_config")}
        print(json.dumps({"options": options, **get_config()}, indent=2))
        return

    if args.n_cpus is not None:
        if args.n_cpus < 1:
            ap.error("--n-cpus must be a positive integer")
        os.environ["SUCOR_N_CPUS"] = str(args.n_cpus)
    if not args.plus or not args.minus:
        ap.error("--plus and --minus are required")
    if args.mode == "fmri" and not args.bold:
        ap.error("--bold is required in fmri mode")
    if args.eddy and args.mode == "dmri":
        missing = [n for n in ("bvals_plus", "bvecs_plus", "bvals_minus", "bvecs_minus")
                   if getattr(args, n) is None]
        if missing:
            ap.error("--eddy needs --"
                     + ", --".join(m.replace("_", "-") for m in missing))
    if args.eddy_iters < 1:
        ap.error("--eddy-iters must be a positive integer")

    try:
        args.pe_axis, args.bold_pe, source, pe_warnings = _cli_pe_axis(
            args.pe_axis, args.bold_pe, args.plus, args.minus,
            args.bold if args.mode == "fmri" else None)
    except ValueError as e:
        ap.error(str(e))
    print(f"PE axis {args.pe_axis} ({source['axis']})"
          + (f", BOLD has the direction of --{args.bold_pe} ({source['bold_pe']})"
             if args.mode == "fmri" else ""))
    for message in pe_warnings:
        print(f"warning: {message}", file=sys.stderr)
    if source["axis"] == "default":
        print("warning: no PhaseEncodingDirection in a JSON sidecar and no --pe-axis: assuming "
              "axis 0. Check that this is the PE axis of your data.", file=sys.stderr)

    # Work out the readout-time factor from the options and the JSON sidecars; stop if only one
    # of the two times is known.
    try:
        field_scale, rescale_info = _cli_field_scale(
            args.mode, args.readout_estimate, args.readout_apply,
            args.plus, args.minus, args.bold)
    except ValueError as e:
        ap.error(str(e))
    trt_plus, trt_minus = _sidecar_readout(args.plus), _sidecar_readout(args.minus)
    if (trt_plus and trt_minus and trt_plus > 0
            and abs(trt_plus - trt_minus) / trt_plus > 0.01):
        print(f"warning: --plus and --minus sidecar TotalReadoutTime differ "
              f"({trt_plus:.6f} s vs {trt_minus:.6f} s); an opposite-PE pair should "
              f"share readout timing.", file=sys.stderr)
    if rescale_info:
        print(f"readout rescale: estimate={rescale_info['t_est']:.6f} s "
              f"({rescale_info['src_est']}), apply={rescale_info['t_app']:.6f} s "
              f"({rescale_info['src_app']}) -> field *= {field_scale:.5f}")

    import nibabel as nib

    def load_full(p):
        img = nib.load(p)
        return np.asanyarray(img.dataobj), img.affine

    def load_3d(p):
        d, a = load_full(p)
        return (d[..., 0] if d.ndim == 4 else d).astype(np.float64), a

    def save(name, data, affine):
        nib.Nifti1Image(data.astype(np.float32), affine).to_filename(
            os.path.join(args.out_dir, name))

    try:
        stems = _output_stems(args.plus, args.minus, args.bold if args.mode == "fmri" else None,
                              args.prefix)
    except ValueError as e:
        ap.error(str(e))
    os.makedirs(args.out_dir, exist_ok=True)

    # dmri: every volume of both inputs is corrected; the field comes from their first volumes.
    # fmri: only the first volume of each fieldmap is needed.
    load_pair = load_full if args.mode == "dmri" else load_3d
    plus, plus_aff = load_pair(args.plus)
    minus, minus_aff = load_pair(args.minus)
    vox = list(np.sqrt((plus_aff[:3, :3] ** 2).sum(axis=0)))

    # fmri mode: the field of the fieldmap pair is applied to the BOLD series
    apply_plus = apply_minus = None
    if args.mode == "fmri":
        bold, bold_aff = load_full(args.bold)
        apply_plus = bold if args.bold_pe == "plus" else None
        apply_minus = bold if args.bold_pe == "minus" else None

    eddy = args.eddy and args.mode == "dmri"
    if eddy:
        import sucor_eddy
        plus_full, minus_full = plus, minus
        bvals_plus, bvecs_plus = np.loadtxt(args.bvals_plus), np.loadtxt(args.bvecs_plus)
        bvals_minus, bvecs_minus = np.loadtxt(args.bvals_minus), np.loadtxt(args.bvecs_minus)
        # the evaluated method estimates the field from each image's mean b0
        plus, minus = sucor_eddy.mean_b0_pair(plus_full, minus_full, bvals_plus, bvals_minus)

    info = {}
    c_plus, c_minus, field, jacobian = sucor(
        plus, minus,
        pe_axis=args.pe_axis,
        tau_charb=args.tau_charb,
        refine=not args.no_refine,
        align_arms=not args.no_align_arms,
        denoise_every=args.denoise_every,
        harmonize_gain=not args.no_gain,
        voxel_sizes=vox,
        device=args.device,
        apply_plus=apply_plus,
        apply_minus=apply_minus,
        field_scale=field_scale,
        jacobian_modulation=args.mode != "fmri" or args.bold_jacobian,
        info_out=info,
    )

    if args.mode == "fmri":
        save(f"{stems['bold']}_corrected.nii.gz",
             c_plus if args.bold_pe == "plus" else c_minus, bold_aff)
        save(f"{stems['pair']}_field.nii.gz", field, plus_aff)
        save(f"{stems['pair']}_jacobian.nii.gz", jacobian, plus_aff)
        print(f"Saved to {args.out_dir}/")
        return

    if eddy:
        plus_ec, minus_ec, bvecs_lr_rot, bvecs_minus_rot = sucor_eddy.eddy_correct_pair(
            plus_full, minus_full, bvals_plus, bvecs_plus, bvals_minus, bvecs_minus, field,
            args.pe_axis, vox, plus_aff, minus_affine=info.get("minus_affine"),
            n_iter=args.eddy_iters)
        save(f"{stems['plus']}_eddy_corrected.nii.gz", plus_ec, plus_aff)
        save(f"{stems['minus']}_eddy_corrected.nii.gz", minus_ec, plus_aff)
        np.savetxt(os.path.join(args.out_dir, f"{stems['plus']}_eddy_rotated_bvecs"), bvecs_lr_rot)
        np.savetxt(os.path.join(args.out_dir, f"{stems['minus']}_eddy_rotated_bvecs"), bvecs_minus_rot)

    # the corrected PE- image stays on the grid of its own acquisition (see sucor())
    save(f"{stems['plus']}_corrected.nii.gz", c_plus, plus_aff)
    save(f"{stems['minus']}_corrected.nii.gz", c_minus, minus_aff)
    save(f"{stems['pair']}_field.nii.gz", field, plus_aff)
    save(f"{stems['pair']}_jacobian.nii.gz", jacobian, plus_aff)
    print(f"Saved to {args.out_dir}/")


if __name__ == "__main__":
    main()
