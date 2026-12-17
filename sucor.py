#!/usr/bin/env python3
"""SUCOR: susceptibility distortion correction for a pair of EPI images acquired with opposite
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

Throughout the estimation the PE axis is moved to the last position; lines along it are called
columns. Stages 2 and 3 run in float64, Stages 0 and 4 in float32, and the corrected images
keep the dtype of the input.

Everything runs on the CPU, with NumPy, SciPy and the compiled kernels of sucor_kernels.pyx.
Stage 4 can also run on a GPU through WebGPU (sucor_webgpu.py, needs the wgpu package).

Eddy-current and motion correction of a diffusion series is in sucor_eddy.py.

Usage:
    sucor --plus plus.nii.gz --minus minus.nii.gz
    sucor --plus plus.nii.gz --minus minus.nii.gz --pe-axis 1 --device webgpu
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import functools
import json
import math
import os
import shutil
import sys
import threading
import time

import numpy as np
import scipy.fft as sfft
from scipy.ndimage import (
    affine_transform,
    binary_erosion,
    gaussian_filter,
    gaussian_filter1d,
    zoom,
)
from scipy.optimize import isotonic_regression

import sucor_webgpu
from sucor_kernels import cdf_lines, ssd_grad, ssd_grad_motion, upsample_trilinear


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

# PE lines per block handed to a thread by the line kernels. It only changes speed.
_BLOCK_LINES = 1024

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

# Names a settings file may use under [constants], and the module variable each one sets.
# BLOCK_LINES only changes speed, not the output.
_CONFIG_CONSTANTS = {k: k for k in (
    "FLUID_SCHEDULE", "STAGE4_PE_SIGMA_MIN", "STAGE4_MOMENTUM", "STAGE0_MOMENTUM",
    "STAGE4_PATIENCE", "JOINT_LR_ROT", "JOINT_LR_TRANS", "FOLD_EPS", "ARM_RESAMPLE_ORDER")}
_CONFIG_CONSTANTS.update(BLOCK_LINES="_BLOCK_LINES")
_CONFIG_INTS = {"STAGE4_PATIENCE", "ARM_RESAMPLE_ORDER", "BLOCK_LINES", "pm_iters", "s3_artur"}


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

_BLAS_LOCK = threading.Lock()
_BLAS_DEPTH = 0
_BLAS_SHARED_ORIG = None


@functools.cache
def _threadpool_controller():
    """Return the process-wide threadpoolctl controller, or None if unavailable."""
    try:
        from threadpoolctl import ThreadpoolController
    except ImportError:
        return None
    return ThreadpoolController()


def _clear_openblas_controlling_thread():
    """Release OpenBLAS controlling-thread ownership in threadpoolctl >= 3.8."""
    try:
        from threadpoolctl import OpenBLASController
    except ImportError:
        return
    clear = getattr(OpenBLASController, "clear_controlling_thread", None)
    if clear is not None:
        clear(force=True)


def _is_per_thread_blas(lib):
    """Return True when ``lib.set_num_threads`` is scoped to the calling thread.

    In ``threadpoolctl < 3.8``, ``OpenBLASController`` always calls the
    process-wide ``openblas_set_num_threads`` even for OpenMP builds. Starting
    in 3.8 (which introduced ``OpenBLASController.clear_controlling_thread``),
    OpenMP OpenBLAS calls ``omp_set_num_threads``, which is per-thread on
    POSIX (``libgomp``/``libomp``/``libiomp``) though still process-wide on
    Windows (MSVC OpenMP). MKL always uses ``MKL_Set_Num_Threads_Local``.
    """
    internal_api = getattr(lib, "internal_api", None)
    if internal_api == "mkl":
        return True
    if (
        internal_api == "openblas"
        and getattr(lib, "threading_layer", None) == "openmp"
        and sys.platform != "win32"
    ):
        try:
            from threadpoolctl import OpenBLASController
        except ImportError:
            return False
        return hasattr(OpenBLASController, "clear_controlling_thread")
    return False


@contextlib.contextmanager
def _blas_single_thread_ctx():
    """Thread-safe single-thread BLAS guard for OpenMP and pthreads BLAS pools.

    Handles both per-thread BLAS libraries (MKL, and POSIX OpenMP OpenBLAS
    under ``threadpoolctl >= 3.8``, where each thread saves and restores its
    own limit) and process-wide BLAS libraries (pthreads/Windows OpenBLAS,
    OpenMP OpenBLAS under ``threadpoolctl < 3.8``, BLIS, and FlexiBLAS,
    coordinated via a lock and reference count).
    """
    global _BLAS_DEPTH, _BLAS_SHARED_ORIG
    ctrl = _threadpool_controller()
    if ctrl is None:
        yield
        return
    blas_libs = ctrl.select(user_api="blas").lib_controllers
    per_thread = [lib for lib in blas_libs if _is_per_thread_blas(lib)]
    shared = [lib for lib in blas_libs if not _is_per_thread_blas(lib)]

    saved_local = [(lib, lib.num_threads) for lib in per_thread]
    entered_shared = False
    try:
        for lib, _ in saved_local:
            lib.set_num_threads(1)

        if shared:
            with _BLAS_LOCK:
                if _BLAS_DEPTH == 0:
                    _clear_openblas_controlling_thread()
                    _BLAS_SHARED_ORIG = [(lib, lib.num_threads) for lib in shared]
                    for lib, _ in _BLAS_SHARED_ORIG:
                        lib.set_num_threads(1)
                _BLAS_DEPTH += 1
                entered_shared = True

        yield
    finally:
        if entered_shared:
            with _BLAS_LOCK:
                _BLAS_DEPTH -= 1
                if _BLAS_DEPTH == 0 and _BLAS_SHARED_ORIG is not None:
                    _clear_openblas_controlling_thread()
                    for lib, orig in _BLAS_SHARED_ORIG:
                        if orig is not None:
                            lib.set_num_threads(orig)
                    _clear_openblas_controlling_thread()
                    _BLAS_SHARED_ORIG = None
        for lib, orig in saved_local:
            if orig is not None:
                lib.set_num_threads(orig)


def _blas_single_thread(fn):
    """Run ``fn`` with the BLAS libraries in the process (OpenBLAS, MKL, ...) limited to one
    thread, and restore them afterwards.

    For code that runs in SUCOR's own threads and makes many small BLAS calls: each call wakes
    the BLAS thread pool, whose threads then keep busy the cores that SUCOR's threads need.
    Safe across concurrent threads via reference counting. Does nothing if threadpoolctl is not
    installed."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _blas_single_thread_ctx():
            return fn(*args, **kwargs)
    return wrapper


def resolve_device(device="auto"):
    """``device`` as "cpu" or "webgpu"; "auto" (or None): WebGPU where a GPU is found, else the
    CPU."""
    device = "auto" if device is None else str(device)
    if device not in ("cpu", "webgpu", "auto"):
        raise ValueError(f"device must be 'cpu', 'webgpu' or 'auto', not {device!r}")
    if device == "cpu":
        return device
    reason = sucor_webgpu.unavailable_reason()
    if reason is None:
        return "webgpu"
    if device == "webgpu":
        raise RuntimeError(f"SUCOR cannot run on WebGPU: {reason}")
    return "cpu"


_POOLS = {}
_THREADS = [None]                                  # the thread count of the SUCOR call in progress


def _num_threads():
    """SUCOR's thread count: that of the call in progress (``_thread_context``), else 1."""
    return _THREADS[0] or 1


def _pool():
    """A thread pool with SUCOR's thread count, kept for reuse."""
    n = _num_threads()
    key = (os.getpid(), n)                         # a forked worker process gets its own pool
    if key not in _POOLS:
        _POOLS[key] = ThreadPoolExecutor(max_workers=n, thread_name_prefix="sucor")
    return _POOLS[key], n


def _cuts(m, k):
    """Boundaries of ``k`` nearly equal consecutive parts of ``range(m)``."""
    return [int(round(i * m / k)) for i in range(k + 1)]


def _on_slabs(job, n):
    """Run ``job(slice)`` over consecutive slices that cover ``range(n)``, one per thread,
    on the thread pool."""
    pool, nt = _pool()
    if nt == 1 or n < 2 * nt:
        job(slice(0, n))
        return
    cuts = _cuts(n, nt)
    list(pool.map(job, map(slice, cuts[:-1], cuts[1:])))


def _on_blocks(job, n, *, size=None):
    """Run ``job(start, stop)`` over consecutive blocks of ``size`` (default ``_BLOCK_LINES``)
    that cover ``range(n)``, on the thread pool. The blocks are smaller than a thread's share,
    so that threads on faster cores take more of them."""
    size = _BLOCK_LINES if size is None else size
    pool, nt = _pool()
    if nt == 1 or n <= size:
        job(0, n)
        return
    list(pool.map(lambda start: job(start, min(start + size, n)), range(0, n, size)))


def _slabs(shape, ax, k):
    """Index tuples of up to ``k`` slabs that cover an array of ``shape``, cut along its longest
    axis other than ``ax``: an operation along ``ax`` can run on each slab on its own."""
    cax = max((d for d in range(len(shape)) if d != ax), key=shape.__getitem__)
    cuts = _cuts(shape[cax], k)
    sl = [slice(None)] * len(shape)
    out = []
    for i in range(k):
        if cuts[i + 1] > cuts[i]:
            sl[cax] = slice(cuts[i], cuts[i + 1])
            out.append(tuple(sl))
    return out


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
    """Number of CPUs SUCOR's worker pools use: the explicit request if given, else
    everything available to this process."""
    return _requested_cpus() or available_cpus()


_THREADS_SET = {}


def configure_threads(n=None):
    """Set the number of CPU threads SUCOR uses (``n``) and return the number in force.

    Without ``n`` the count is, in this order: an earlier ``configure_threads(n)``;
    SUCOR_N_CPUS if set; else the CPUs this process may use (``available_cpus()``).

    The output does not depend on ``n``: the CPU result is bit-identical for any thread
    count."""
    if n is not None:
        _THREADS_SET["requested"] = int(n)
    return max(1, int(_THREADS_SET.get("requested") or cpu_budget()))


def _resolve_num_threads(num_threads):
    """``num_threads`` as a count; None: the count ``configure_threads()`` gives."""
    return configure_threads() if num_threads is None else max(1, int(num_threads))


@contextlib.contextmanager
def _threads(num_threads=None):
    """Context: SUCOR's own threads number ``num_threads`` (default: ``configure_threads()``).

    The threads are SUCOR's own pool (``_pool``): every stage is cut into slabs of a volume or
    blocks of lines, and each thread works through them with NumPy, SciPy and compiled calls
    that release the GIL. The results do not depend on the thread count."""
    old = _THREADS[0]
    _THREADS[0] = _resolve_num_threads(num_threads)
    try:
        yield
    finally:
        _THREADS[0] = old


@contextlib.contextmanager
def _thread_context():
    """Context of a SUCOR call: sets its thread count (``configure_threads``) and restores the
    previous state on exit. A call made inside another keeps the outer call's count."""
    if _THREADS[0] is not None:
        yield
        return
    with _threads():
        yield


def _with_thread_context(fn):
    """Run ``fn`` inside ``_thread_context``."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _thread_context():
            return fn(*args, **kwargs)
    return wrapper


def _float_voxel_sizes(voxel_sizes):
    """``voxel_sizes`` as a list of Python floats (NumPy scalars would change the precision of
    what they are multiplied with)."""
    return [float(v) for v in voxel_sizes]


# Sum-conserving resampling of PE lines (Stages 2 and 5)
# ============================================================================


def _pe_edges(n):
    """Voxel edges of a PE line of ``n`` voxels, in voxel coordinates."""
    return np.arange(n + 1, dtype=np.float64) - 0.5


def _cdf_batch(rho):
    """CDF from density. rho: (N, n) -> cdf: (N, n + 1)."""
    N, n = rho.shape
    cdf = np.zeros((N, n + 1), dtype=np.float64)
    np.cumsum(np.clip(rho, 0.0, None), axis=1, out=cdf[:, 1:])
    return cdf


def _row_offsets(cdf_last):
    """Offsets that make the rows' CDFs one increasing sequence
    (``_inverse_cdf_batch``)."""
    offsets = np.zeros(len(cdf_last), dtype=np.float64)
    if len(cdf_last) > 1:
        offsets[1:] = np.cumsum(cdf_last[:-1] + 1.0)
    return offsets


def _inverse_cdf_batch(cdf, masses, edges, eps, offsets):
    """Batch generalized inverse CDF via an offset-searchsorted trick.

    ``offsets``: the rows' ``_row_offsets``; when the rows are a block of a
    larger batch, the whole batch's (the result depends on them in the last
    bits)."""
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


def _pushforward_batch(rho, mapped_edges, *, eps=1e-12):
    """Fold-aware pushforward. rho: (N, n), mapped_edges: (N, n + 1)."""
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

    max_spread = min(
        int(np.ceil(np.max(np.abs(mapped_edges - _pe_edges(n)[None, :])))) + 2,
        n,
    )
    # Every source voxel j spreads its mass over the destination voxels
    # j + dk it overlaps.
    for dk in range(-max_spread, max_spread + 1):
        j0, j1 = max(0, -dk), min(n, n - dk)  # sources with j + dk on the grid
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
        # a voxel squeezed to zero width puts all its mass where it lands
        narrow_match = nearest_k[:, src] == k_sel[None, :]
        narrow_contrib = np.where(narrow[:, src] & narrow_match, mass[:, src], 0.0)
        out[:, j0 + dk : j1 + dk] += np.where(
            narrow[:, src], narrow_contrib, wide_contrib
        )

    return out


def _flat_index(idx):
    """Indices into the raveled (N, n + 1) CDF array of its entries
    ``[row, idx[row]]``. One flat gather per volume is cheaper than indexing
    with a row and a column array."""
    N, m = idx.shape
    return idx + (np.arange(N, dtype=np.intp) * m)[:, None]


def _linear_weights(mapped_edges):
    """Where each mapped edge falls on the voxel grid: (flat index of the
    voxel edge on its left, of the one on its right, weight of the right one).

    This depends on the field only, so Stage 5 computes it once per arm and
    uses it for every volume."""
    n = mapped_edges.shape[1] - 1
    orig_edges = _pe_edges(n)
    me = np.clip(mapped_edges, orig_edges[0], orig_edges[-1])

    idx_r = np.searchsorted(orig_edges, me.ravel(), side="right").reshape(me.shape)
    idx_r = np.clip(idx_r, 1, n)
    idx_l = idx_r - 1
    w = (me - orig_edges[idx_l]) / np.maximum(
        orig_edges[idx_r] - orig_edges[idx_l], 1e-12
    )
    flat_l = _flat_index(idx_l)
    return flat_l, flat_l + 1, w


def _pullback_batch(rho, mapped_edges, *, weights=None):
    """Mass-conserving CDF pullback. rho: (N, n), mapped_edges: (N, n + 1).
    ``weights``: ``_linear_weights(mapped_edges)`` if already computed."""
    cdf = _cdf_batch(rho)
    if weights is None:
        weights = _linear_weights(mapped_edges)
    flat_l, flat_r, w = weights
    c_l = np.take(cdf, flat_l)
    c_r = np.take(cdf, flat_r)
    cdf_mapped = c_l + w * (c_r - c_l)
    return np.abs(np.diff(cdf_mapped, axis=1))


def _cubic_weights(mapped_edges):
    """``_linear_weights`` for ``_pullback_batch_cubic``: (flat index of the
    left edge of the voxel that holds each mapped edge, of its right edge,
    the four cubic Hermite basis values at its position in the voxel)."""
    n = mapped_edges.shape[1] - 1
    me = np.clip(mapped_edges, -0.5, n - 0.5)
    i = np.clip(np.floor(me + 0.5).astype(np.intp), 0, n - 1)
    t = me - (i - 0.5)
    t2 = t * t
    t3 = t2 * t
    flat = _flat_index(i)
    return (
        flat,
        flat + 1,
        2 * t3 - 3 * t2 + 1,
        t3 - 2 * t2 + t,
        -2 * t3 + 3 * t2,
        t3 - t2,
    )


def _pullback_batch_cubic(rho, mapped_edges, *, weights=None):
    """Mass-conserving pullback with a monotone cubic interpolant of the CDF.

    ``_pullback_batch`` interpolates the CDF linearly between voxel edges,
    which for a sub-voxel shift is linear interpolation of the image. Here the
    CDF is a cubic Hermite spline whose slope at each voxel edge is the
    harmonic mean of the two neighboring voxels (Fritsch and Carlson), zero
    next to an empty voxel. The CDF stays monotone, so the output is
    non-negative, and the output sum along the line still equals the input
    sum exactly. ``weights``: ``_cubic_weights(mapped_edges)`` if already
    computed."""
    r = np.clip(rho, 0.0, None)
    cdf = _cdf_batch(r)
    m = np.zeros_like(cdf)
    a, b = r[:, :-1], r[:, 1:]
    m[:, 1:-1] = np.where(
        (a > 0) & (b > 0), 2.0 * a * b / np.maximum(a + b, 1e-300), 0.0
    )
    m[:, 0] = r[:, 0]
    m[:, -1] = r[:, -1]
    if weights is None:
        weights = _cubic_weights(mapped_edges)
    flat_l, flat_r, h00, h10, h01, h11 = weights
    cm = (
        h00 * np.take(cdf, flat_l)
        + h10 * np.take(m, flat_l)
        + h01 * np.take(cdf, flat_r)
        + h11 * np.take(m, flat_r)
    )
    return np.abs(np.diff(cm, axis=1))


def _edges_from_field(field_lines):
    """Voxel-center displacements (N, n) -> voxel-edge displacements
    (N, n + 1).

    The two field-of-view end edges take the displacement of the interior
    edge next to them (see ``_FluidSSD._edges_field``)."""
    n = field_lines.shape[1]
    u = np.empty((field_lines.shape[0], n + 1), dtype=np.float64)
    u[:, 1:-1] = 0.5 * (field_lines[:, :-1] + field_lines[:, 1:])
    if n > 2:
        u[:, 0] = u[:, 1]
        u[:, -1] = u[:, -2]
    else:
        u[:, 0] = field_lines[:, 0]
        u[:, -1] = field_lines[:, -1]
    return u


# ============================================================================
# Stage 2: column-wise optimal transport
# ============================================================================


def compute_column_ot(a_lines, b_lines, *, eps=1e-8, mass_floor_pct=1.0):
    """Closed-form 1-D optimal transport displacement of every PE column.

    Each column of the PE+ (``a``) and PE- (``b``) images is treated as a
    non-negative 1-D measure along PE. Both are mapped onto their McCann
    midpoint, and the signed half-displacement is read off the two inverse
    CDFs.

    Parameters
    ----------
    a_lines, b_lines : ndarray (N, n)
        PE+ and PE- columns.
    eps : float, optional
        Numerical floor.
    mass_floor_pct : float, optional
        Columns whose larger mass is below this percentile of the non-empty
        columns are marked invalid and get zero displacement.

    Returns
    -------
    field_lines : ndarray (N, n)
        Voxel-center displacement, in voxels, scaled by the column confidence.
    line_conf : ndarray (N,)
        ``min(m_a, m_b) / max(m_a, m_b)`` per column.
    valid : ndarray (N,)
        Columns above the mass floor.
    """
    if TUNE["mass_floor_pct"] is not None:
        mass_floor_pct = TUNE["mass_floor_pct"]
    N, n = a_lines.shape
    edges = _pe_edges(n)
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
    line_conf[idx_v] = np.minimum(ma_v, mb_v) / np.maximum(np.maximum(ma_v, mb_v), eps)
    mbar = 0.5 * (ma_v + mb_v)
    field0[idx_v] = _column_ot_blocks(
        a_lines, b_lines, idx_v, ma_v, mb_v, mbar, line_conf, edges, eps
    )
    return field0, line_conf, valid


def _column_ot_blocks(a_lines, b_lines, idx_v, ma_v, mb_v, mbar, line_conf, edges, eps):
    """The valid lines' field, computed on blocks of lines in threads.

    Every operation is per line except the row offsets of
    ``_inverse_cdf_batch``, which are computed for the whole batch first, so
    the result does not depend on the blocks."""
    pool, nt = _pool()
    nv = len(idx_v)
    nb = max(nt, -(-nv // 1024))
    cuts = _cuts(nv, nb)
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
            _pushforward_batch(ra, 0.5 * (edges_row + t_ab), eps=eps)
            + _pushforward_batch(rb, 0.5 * (edges_row + t_ba), eps=eps)
        )
        mmid = np.sum(rho_mid, axis=1)
        renorm = mmid > eps
        rho_mid[renorm] *= (mbar[sl][renorm] / mmid[renorm])[:, None]
        # the field: half the difference of the maps from the midpoint to
        # each arm
        fm = _cdf_batch(rho_mid)
        s_to_a = _inverse_cdf_batch(fa, fm, edges, eps, oa)
        s_to_b = _inverse_cdf_batch(fb, fm, edges, eps, ob)
        u_edges = 0.5 * (s_to_a - s_to_b)
        u_centers = 0.5 * (u_edges[:, :-1] + u_edges[:, 1:])
        u_centers *= line_conf[idx_v[sl], None]
        return u_centers

    return np.concatenate(list(pool.map(rest, range(len(blocks)))), axis=0)


# ============================================================================
# Stage 3: Charbonnier regularization (FFT-preconditioned half-quadratic IRLS)
# ============================================================================
# The arithmetic is NumPy's, on slabs of the volume in threads. A slab is
# computed exactly as the whole volume would be, and every sum runs over the
# whole array, so the result does not depend on the thread count.


def _mad_std(x):
    """Standard deviation from the median absolute deviation."""
    return np.median(np.abs(x - np.median(x))) / 0.6745


def _cross_pe_grad_std(u):
    """MAD-based noise estimate of the gradients across the axes of ``u``
    other than the last."""
    gc = np.concatenate([np.diff(u, axis=ax).ravel() for ax in range(u.ndim - 1)])
    nz = gc[gc != 0]
    if len(nz) < 10:
        return 0.0
    return float(_mad_std(nz))


def _mad_noise(vals):
    if len(vals) < 10:
        return None
    return max(float(_mad_std(vals) / np.sqrt(2.0)), 1e-3)


def _estimate_field_noise(field0, valid_mask):
    """Per-axis MAD noise of the field from the finite differences that end
    on a voxel of ``valid_mask`` (an axis with too few differences: all axes
    pooled)."""
    ndim = field0.ndim
    fallback = max(
        float(np.std(field0[field0 != 0])) * 0.1 if np.any(field0 != 0) else 0.1,
        1e-3,
    )
    all_diffs = []
    per_axis = []
    for ax in range(ndim):
        sl = [slice(None)] * ndim
        sl[ax] = slice(1, None)
        vals = np.diff(field0, axis=ax)[valid_mask[tuple(sl)]]
        s = _mad_noise(vals)
        per_axis.append(s)
        if s is not None:
            all_diffs.append(vals)
    if not all_diffs:
        return [fallback] * ndim
    overall = _mad_noise(np.concatenate(all_diffs)) or fallback
    return [s if s is not None else overall for s in per_axis]


_SQRT2 = float(np.sqrt(2.0))


def _narrow(u, ax, start, length):
    """View of ``length`` indices of axis ``ax`` of ``u``, from ``start``."""
    return u[(slice(None),) * ax + (slice(start, start + length),)]


def _diag_slices(u, ax0, ax1, direction):
    """(dst, src) views of a diagonal difference in the (ax0, ax1) plane:
    u[i+1, j+1] - u[i, j] (direction +1) or u[i+1, j] - u[i, j+1]
    (direction -1)."""
    n0, n1 = u.shape[ax0], u.shape[ax1]
    hi, lo = _narrow(u, ax0, 1, n0 - 1), _narrow(u, ax0, 0, n0 - 1)
    if direction == 1:
        return _narrow(hi, ax1, 1, n1 - 1), _narrow(lo, ax1, 0, n1 - 1)
    return _narrow(hi, ax1, 0, n1 - 1), _narrow(lo, ax1, 1, n1 - 1)


def _apply_artur_op(u, w_data, w_axis, w_diag, shape):
    """The operator of one reweighting step: the data term plus the weighted
    axis and diagonal difference operators.

    ``w_axis`` holds (lam * w, ax) and ``w_diag`` (0.25 * lam * w, ax0, ax1,
    direction), pre-scaled once per step, and each term is scattered straight
    into the output.

    The operator runs on slabs of the first axis on the thread pool. A slab is
    computed with one more plane on each side, which gives every voxel inside
    it all of its terms, in the same order."""
    u = u.reshape(shape)
    n0 = shape[0]
    if len(shape) < 2:
        return _artur_op(u, w_data, w_axis, w_diag).reshape(-1)
    out = np.empty_like(u)

    def job(sl):
        lo, hi = max(sl.start - 1, 0), min(sl.stop + 1, n0)

        def cut(w, ax):  # the weights of the differences inside [lo, hi)
            return w[lo : hi - 1] if ax == 0 else w[lo:hi]

        o = _artur_op(
            u[lo:hi],
            w_data[lo:hi],
            [(cut(lw, ax), ax) for lw, ax in w_axis],
            [(cut(lw, ax0), ax0, ax1, d) for lw, ax0, ax1, d in w_diag],
        )
        out[sl] = o[sl.start - lo : sl.stop - lo]

    _on_slabs(job, n0)
    return out.reshape(-1)


def _artur_op(u, w_data, w_axis, w_diag):
    shape = u.shape
    out = w_data * u
    for lw, ax in w_axis:
        n = shape[ax]
        g = lw * np.diff(u, axis=ax)
        lo, hi = _narrow(out, ax, 0, n - 1), _narrow(out, ax, 1, n - 1)
        lo -= g
        hi += g
    for lw, ax0, ax1, direction in w_diag:
        dst, src = _diag_slices(u, ax0, ax1, direction)
        g = lw * (dst - src)
        odst, osrc = _diag_slices(out, ax0, ax1, direction)
        odst += g
        osrc -= g
    return out


def _slab_map(fn, u, axes):
    """``fn(u)`` for an elementwise ``fn`` of differences of ``u`` along
    ``axes``, computed on slabs of another axis on the thread pool."""
    free = [d for d in range(u.ndim) if d not in axes]
    if not free:
        return fn(u)
    ax = max(free, key=u.shape.__getitem__)
    shape = list(u.shape)
    for d in axes:
        shape[d] -= 1
    out = np.empty(shape, dtype=u.dtype)

    def job(sl):
        _narrow(out, ax, sl.start, sl.stop - sl.start)[...] = fn(
            _narrow(u, ax, sl.start, sl.stop - sl.start)
        )

    _on_slabs(job, u.shape[ax])
    return out


def _const_weight_symbol(shape, lams, w_axis_means, w_diag_means):
    """Fourier symbol of the operator with every weight replaced by its mean.

    ``lams``: the regularization weight of each axis. The symbol is the
    preconditioner of the conjugate gradients and, with unit weights, the L2
    problem of the Morozov search."""
    ndim = len(shape)
    K = np.ones(shape, dtype=np.float64)
    for ax in range(ndim):
        k = np.fft.fftfreq(shape[ax]) * 2.0 * np.pi
        sym1d = 2.0 * (1.0 - np.cos(k))
        slc = [1] * ndim
        slc[ax] = shape[ax]
        K = K + (lams[ax] * w_axis_means[ax]) * sym1d.reshape(slc)
    pair_idx = 0
    for i in range(ndim):
        for j in range(i + 1, ndim):
            lam_ij = np.sqrt(lams[i] * lams[j])
            k_i = np.fft.fftfreq(shape[i]) * 2.0 * np.pi
            k_j = np.fft.fftfreq(shape[j]) * 2.0 * np.pi
            w_plus, w_minus = w_diag_means[pair_idx]
            term = (
                0.5
                * lam_ij
                * (
                    w_plus * (1.0 - np.cos(k_i[:, None] + k_j[None, :]))
                    + w_minus * (1.0 - np.cos(k_i[:, None] - k_j[None, :]))
                )
            )
            slc = [1] * ndim
            slc[i] = shape[i]
            slc[j] = shape[j]
            K = K + term.reshape(slc)
            pair_idx += 1
    return K


_FFT_SLAB = 8  # planes per piece of the threaded FFTs


def _on_fixed_blocks(job, n, size):
    """Run ``job(start, stop)`` over consecutive blocks of ``size`` that cover ``range(n)``, on
    the thread pool. Unlike ``_on_blocks`` the blocks are the same for any thread count."""
    starts = range(0, n, size)
    pool, nt = _pool()
    if nt == 1 or n <= size:
        for start in starts:
            job(start, min(start + size, n))
        return
    list(pool.map(lambda start: job(start, min(start + size, n)), starts))


def _rfftn(x):
    """``scipy.fft.rfftn`` of a real array of 2 or more dimensions, on SUCOR's threads.

    SciPy's own threads (``workers``) change the last digits of the result with their number,
    because the lines a thread gets decide which of them are transformed together in one SIMD
    vector. Here the array is cut into slabs of a fixed size, each transformed by one thread,
    so the result is the same for any thread count."""
    nd = x.ndim
    half = np.empty(x.shape[:-1] + (x.shape[-1] // 2 + 1,), dtype=np.complex128)
    inner = tuple(range(1, nd))

    def rows(a, b):
        half[a:b] = sfft.rfftn(x[a:b], axes=inner, workers=1)

    _on_fixed_blocks(rows, x.shape[0], _FFT_SLAB)
    out = np.empty_like(half)

    def first_axis(a, b):
        out[:, a:b] = sfft.fft(half[:, a:b], axis=0, workers=1)

    _on_fixed_blocks(first_axis, x.shape[1], _FFT_SLAB)
    return out


def _irfftn(X, shape):
    """Inverse of ``_rfftn``: a real array of ``shape``."""
    nd = len(shape)
    half = np.empty_like(X)
    inner = tuple(range(1, nd))

    def first_axis(a, b):
        half[:, a:b] = sfft.ifft(X[:, a:b], axis=0, workers=1)

    _on_fixed_blocks(first_axis, X.shape[1], _FFT_SLAB)
    out = np.empty(shape, dtype=np.float64)

    def rows(a, b):
        out[a:b] = sfft.irfftn(half[a:b], s=shape[1:], axes=inner, workers=1)

    _on_fixed_blocks(rows, shape[0], _FFT_SLAB)
    return out


def _rfft_half(K):
    """The rfft half of a real, even Fourier symbol."""
    return np.ascontiguousarray(K[..., : K.shape[-1] // 2 + 1])


def _morozov_lambda_l2(field0, valid, sigma_pe_target, pe_ratio):
    """Regularization weight by the discrepancy principle on the L2 problem
    (closed form in Fourier space): bisection on lambda until the cross-PE
    gradient noise of the solution matches ``sigma_pe_target``."""
    shape = field0.shape
    ndim = len(shape)
    f_hat = _rfftn(field0 * valid)

    def solve(lam_perp):
        K = _const_weight_symbol(
            shape,
            [lam_perp] * (ndim - 1) + [lam_perp * pe_ratio],
            [1.0] * ndim,
            [(1.0, 1.0)] * (ndim * (ndim - 1) // 2),
        )
        return _irfftn(f_hat / np.maximum(_rfft_half(K), 1e-12), shape)

    lo, hi = 1e-3, 1e4
    best_lam = 1.0
    for _ in range(20):
        mid = float(np.sqrt(lo * hi))
        gn = _cross_pe_grad_std(solve(mid))
        if abs(gn - sigma_pe_target) / max(sigma_pe_target, 1e-12) < 0.05:
            return mid
        if gn > sigma_pe_target:
            lo = mid
        else:
            hi = mid
        best_lam = mid
    return best_lam


def _pcg(matvec, psolve, b, x0, rtol, maxiter):
    """``scipy.sparse.linalg.cg``, step for step, with sums that do not go
    through BLAS (whose threads would change the last bits)."""

    def dot(a, c):
        return float(np.sum(a * c))

    x = x0.copy()
    bnrm2 = math.sqrt(dot(b, b))
    atol = rtol * bnrm2
    if bnrm2 == 0:
        return b.copy()
    r = b - matvec(x) if np.any(x != 0) else b.copy()
    rho_prev, p = None, None
    for it in range(maxiter):
        if math.sqrt(dot(r, r)) < atol:
            return x
        z = psolve(r)
        rho_cur = dot(r, z)
        if it > 0:
            p = p * (rho_cur / rho_prev) + z
        else:
            p = z.copy()
        q = matvec(p)
        alpha = rho_cur / dot(p, q)
        x = x + alpha * p
        r = r - alpha * q
        rho_prev = rho_cur
    return x


@_with_thread_context
@_blas_single_thread
def fast_charbonnier(
    field0,
    valid_field,
    *,
    tau=1.5,
    n_artur=5,
    cg_maxiter=20,
    cg_tol=1e-4,
    verbose=False,
):
    r"""Edge-preserving regularization of a PE-last field (Stage 3).

    Minimizes

    .. math::

        E(u) = \frac{1}{2}\|u - u_0\|^2_{valid}
             + \sum_i \lambda_i \sum \phi(D_i u)
             + \frac{1}{2} \sum_{i<j} \sqrt{\lambda_i \lambda_j}
               \sum \phi(D^{\pm}_{ij} u / \sqrt{2})

    with the Charbonnier potential
    :math:`\phi(t) = (2/\delta)(\sqrt{\delta^2 + t^2} - \delta)`, axial
    differences :math:`D_i` and diagonal differences :math:`D^{\pm}_{ij}`
    (a diagonal step is :math:`\sqrt{2}` voxels long).
    The PE penalty is up-weighted by the squared ratio of the PE and cross-PE
    noise, :math:`\delta = \tau \sigma_\perp`, and :math:`\lambda_\perp`
    is set by the Morozov discrepancy principle on the constant-weight
    problem. The solver is half-quadratic IRLS with FFT-preconditioned
    conjugate gradients.

    Parameters
    ----------
    field0 : ndarray
        Raw field, PE axis last.
    valid_field : ndarray of bool
        Voxels whose data term is used.
    tau : float, optional
        Edge knee in units of the cross-PE field noise.
    n_artur : int, optional
        Maximum outer IRLS iterations.
    cg_maxiter : int, optional
        Conjugate-gradient iterations per IRLS step.
    cg_tol : float, optional
        Relative CG tolerance.
    verbose : bool, optional
        Log the IRLS progress.

    Returns
    -------
    field : ndarray
        The regularized field, PE axis last.

    Notes
    -----
    The energy is convex and the iteration starts from ``field0``.
    """
    shape = field0.shape
    ndim = field0.ndim

    per_axis = _estimate_field_noise(field0, valid_field)
    sigma_pe = per_axis[-1]
    sigma_cross = float(np.mean(per_axis[:-1]))
    delta = tau * sigma_cross
    pe_ratio = (sigma_pe / max(sigma_cross, 1e-8)) ** 2

    f0 = np.ascontiguousarray(field0, dtype=np.float64)
    valid_f = valid_field.astype(np.float64)

    def weight_fn(t):
        # Charbonnier IRLS weight: phi'(t) / (2 t)
        return 1.0 / (delta * np.sqrt(delta * delta + t * t))

    lam_perp = _morozov_lambda_l2(f0, valid_f, sigma_pe, pe_ratio)
    lam_pe = lam_perp * pe_ratio
    lams = [lam_perp] * (ndim - 1) + [lam_pe]
    if verbose:
        print(
            f"  charbonnier: lam_perp={lam_perp:.3e} lam_pe={lam_pe:.3e} "
            f"delta={delta:.3f}"
        )

    diag_pairs = [
        (i, j, d) for i in range(ndim) for j in range(i + 1, ndim) for d in (+1, -1)
    ]

    u = f0.copy()
    rhs = (valid_f * f0).reshape(-1)

    for it in range(n_artur):
        w_axis_list, w_axis_means = [], []
        for ax in range(ndim):
            w = _slab_map(lambda v, ax=ax: weight_fn(np.diff(v, axis=ax)), u, (ax,))
            w_axis_list.append((_slab_map(lambda v, ax=ax: lams[ax] * v, w, ()), ax))
            w_axis_means.append(float(np.mean(w)))

        w_diag_list, means = [], []
        for ax0, ax1, direction in diag_pairs:

            def diag_weight(v, *, ax0=ax0, ax1=ax1, direction=direction):
                dst, src = _diag_slices(v, ax0, ax1, direction)
                return weight_fn((dst - src) / _SQRT2)

            w = _slab_map(diag_weight, u, (ax0, ax1))
            lam = np.sqrt(lams[ax0] * lams[ax1])
            lw = _slab_map(lambda v, lam=lam: (0.25 * lam) * v, w, ())
            w_diag_list.append((lw, ax0, ax1, direction))
            means.append(float(np.mean(w)))
        # (+1, -1) of each pair of axes
        w_diag_means = list(zip(means[0::2], means[1::2]))

        matvec = functools.partial(
            _apply_artur_op,
            w_data=valid_f,
            w_axis=w_axis_list,
            w_diag=w_diag_list,
            shape=shape,
        )
        symbol = _const_weight_symbol(shape, lams, w_axis_means, w_diag_means)
        precond = functools.partial(
            _fft_precond,
            inv_sym=_rfft_half(1.0 / np.maximum(symbol, 1e-8)),
            shape=shape,
        )

        u_new = _pcg(matvec, precond, rhs, u.reshape(-1), cg_tol, cg_maxiter).reshape(
            shape
        )
        change = math.sqrt(float(np.mean((u_new - u) ** 2)))
        u = u_new
        if verbose:
            print(
                f"  IRLS {it + 1}/{n_artur}: change={change:.5f} "
                f"xPE_noise={_cross_pe_grad_std(u):.4f}"
            )
        if change < 1e-5:
            break

    return u


def _fft_precond(r, *, inv_sym, shape):
    """The constant-weight Fourier preconditioner applied to the vector ``r``."""
    return _irfftn(_rfftn(r.reshape(shape)) * inv_sym, shape).reshape(-1)


# ============================================================================
# Stage 4: fluid CDF-SSD refinement
# ============================================================================
# The field descends the sum of squared differences (SSD) between the two
# corrected images, each obtained by the sum-conserving pullback of Stage 5
# (``sucor_kernels.pyx``). Each step's gradient is smoothed by an
# anisotropic Gaussian (the fluid regularization) and scaled so that the
# largest field change is the level's maximum step; every ``denoise_every``
# steps the field goes through an edge-aware diffusion. Coarse levels first.


def _gaussian_mt(x, sigmas, *, order=None):
    """``scipy.ndimage.gaussian_filter(x, sigmas, mode="nearest")`` with each
    axis' line filter run on slabs in threads (SciPy releases the GIL there).

    The code per line is the same, so the bits are the same. ``order``: the
    axes in the order they are filtered (default 0, 1, ...; the intermediate
    results are rounded to ``x.dtype``, so the order is part of the result)."""
    pool, nt = _pool()
    cur, out = x, None
    for ax in range(x.ndim) if order is None else order:
        sg = float(sigmas[ax])
        if not sg > 1e-15:
            continue
        if out is None:
            out = np.empty(x.shape, dtype=x.dtype)

        def job(sl, *, cur=cur, ax=ax, sg=sg, out=out):
            gaussian_filter1d(cur[sl], sg, axis=ax, output=out[sl], mode="nearest")

        list(pool.map(job, _slabs(x.shape, ax, nt)))
        cur = out
    return x.copy() if out is None else out


def _fwhm_to_sigma(fwhm):
    return fwhm / math.sqrt(8 * math.log(2))


def _smooth(v, fwhm_mm, vox_mm):
    """Gaussian smoothing of a float32 volume, FWHM in mm."""
    if fwhm_mm <= 0:
        return v
    sig = _fwhm_to_sigma(fwhm_mm)
    return _gaussian_mt(v, [sig / d for d in vox_mm])


def _block_sub(v, ss):
    if ss <= 1:
        return v
    pads = [(0, (ss - s % ss) % ss) for s in v.shape]
    if any(p[1] for p in pads):
        v = np.pad(v, pads, mode="edge")
    a, b, c = v.shape
    return (
        v.reshape(a // ss, ss, b // ss, ss, c // ss, ss)
        .mean(axis=(1, 3, 5))
        .astype(np.float32)
    )


def _upsample(f, target, ss):
    """Trilinear resampling of a block-averaged float32 volume back to ``target``."""
    f = np.ascontiguousarray(f, dtype=np.float32)
    out = np.empty(tuple(target), dtype=np.float32)
    _on_blocks(
        lambda lo, hi: upsample_trilinear(f, out[lo:hi], lo, ss),
        out.shape[0],
        size=8,
    )
    return out


def _pm_denoise(u, axes, delta, *, n_it=4, dt=0.2):
    """Edge-aware (Perona-Malik) diffusion of the field along ``axes`` (the
    cross-PE axes), with the Charbonnier conductance
    ``1 / sqrt(1 + (d / delta)^2)``.

    Flat regions diffuse while sharp displacement edges (air-tissue
    boundaries) are kept; the PE axis is left untouched. Runs on slabs in
    threads: a slab is cut along an axis other than the one differenced, so
    it needs no neighbors. A new array is returned."""
    pool, nt = _pool()
    nd = u.ndim
    for _ in range(n_it):
        upd = np.zeros_like(u)
        for ax in axes:
            lo = [slice(None)] * nd
            lo[ax] = slice(0, -1)
            hi = [slice(None)] * nd
            hi[ax] = slice(1, None)

            def job(sl, *, u=u, upd=upd, ax=ax, lo=tuple(lo), hi=tuple(hi)):
                d = np.diff(u[sl], axis=ax)
                flux = (1.0 / np.sqrt(1.0 + (d / delta) ** 2)) * d
                up = upd[sl]
                up[lo] += flux
                up[hi] -= flux

            list(pool.map(job, _slabs(u.shape, ax, nt)))
        u = u + dt * upd
    return u


class _FluidSSD:
    """SSD between the two corrected images of one level and its gradient in
    the field, PE last.

    The PE+ image's CDF is computed once; so is the PE- image's unless that
    image changes at every step (joint motion, ``b_pe=None``)."""

    def __init__(self, a_pe, *, b_pe=None):
        self.shape = tuple(a_pe.shape)
        self.n = self.shape[-1]
        self.N = int(np.prod(self.shape[:-1]))
        self.cdf_a = self._cdf(a_pe)
        self.cdf_b = None if b_pe is None else self._cdf(b_pe)
        self.den = 4.0 * self.N * self.n
        self._line_ssd = np.empty(self.N, dtype=np.float64)

    def _cdf(self, img):
        lines = np.ascontiguousarray(img).reshape(self.N, self.n)
        cdf = np.empty((self.N, self.n + 1), dtype=lines.dtype)
        _on_blocks(lambda lo, hi: cdf_lines(lines[lo:hi], cdf[lo:hi]), self.N)
        return cdf

    def _lines(self, u):
        return np.ascontiguousarray(u, dtype=self.cdf_a.dtype).reshape(self.N, self.n)

    def value_grad(self, u):
        """(SSD, gradient with u's shape). ``u``: PE last."""
        g = np.empty((self.N, self.n), dtype=self.cdf_a.dtype)
        lines, ssd = self._lines(u), self._line_ssd

        def job(lo, hi):
            ssd_grad(
                self.cdf_a[lo:hi],
                self.cdf_b[lo:hi],
                lines[lo:hi],
                g[lo:hi],
                ssd[lo:hi],
                self.den,
            )

        _on_blocks(job, self.N)
        return float(ssd.sum()) / self.den, g.reshape(self.shape)

    def value_grad_motion(self, u, pe, vol, rot, shift, spacing, step, origin):
        """SSD when the PE- image is ``vol`` moved rigidly: for the voxel
        with index ``i`` of the level's grid, at the point
        ``x = i * step + origin``, ``vol`` at the voxel coordinates
        ``(rot @ x + shift) / spacing`` (the pullback out(x) = vol(A x)).
        ``u``: PE last; ``vol``: original orientation, ``pe`` its PE axis.
        Returns (SSD, gradient in ``u``, in ``rot``, in ``shift``)."""
        g = np.empty((self.N, self.n), dtype=self.cdf_a.dtype)
        line_motion = np.empty((self.N, 12), dtype=np.float64)

        lines, ssd = self._lines(u), self._line_ssd
        vol = np.ascontiguousarray(vol, dtype=self.cdf_a.dtype)
        rot, shift, spacing, step, origin = (
            np.ascontiguousarray(v, dtype=np.float64)
            for v in (rot, shift, spacing, step, origin)
        )

        def job(lo, hi):
            ssd_grad_motion(
                self.cdf_a[lo:hi],
                lines[lo:hi],
                vol,
                rot,
                shift,
                spacing,
                step,
                origin,
                pe,
                lo,
                self.shape[1],
                g[lo:hi],
                ssd[lo:hi],
                line_motion[lo:hi],
                self.den,
            )

        _on_blocks(job, self.N)
        gm = line_motion.sum(axis=0)
        ssd = float(ssd.sum()) / self.den
        return ssd, g.reshape(self.shape), gm[3:].reshape(3, 3), gm[:3]


# -- joint motion (Stage 0) --------------------------------------------------


def _rotation(w):
    """Rotation matrix of the rotation vector ``w`` and its derivatives:
    ``dR[k]`` is the derivative in ``w[k]``."""
    w = np.asarray(w, dtype=np.float64)
    th2 = float(w @ w)
    K = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])
    if th2 < 1e-8:  # series of sin(t) / t and (1 - cos(t)) / t^2
        a, b = 1 - th2 / 6, 0.5 - th2 / 24
        da, db = -w / 3, -w / 12
    else:
        th = math.sqrt(th2)
        a, b = math.sin(th) / th, (1 - math.cos(th)) / th2
        da = w * (th * math.cos(th) - math.sin(th)) / (th2 * th)
        db = w * (th * math.sin(th) - 2 * (1 - math.cos(th))) / (th2 * th2)
    K2 = K @ K
    R = np.eye(3) + a * K + b * K2
    dR = np.empty((3, 3, 3))
    for k in range(3):
        E = np.zeros((3, 3))
        i, j = (k + 1) % 3, (k + 2) % 3
        E[j, i], E[i, j] = 1.0, -1.0
        dR[k] = da[k] * K + a * E + db[k] * K2 + b * (E @ K + K @ E)
    return R, dR


def _pe_pair_rigid_transform(rot, trans, center, pe_axis):
    """4x4 world transform from a rotation vector ``rot`` [3] and the
    cross-PE translation ``trans`` [2], rotating about ``center``."""
    R, _ = _rotation(rot)
    c = np.asarray(center, dtype=np.float64)
    t = np.zeros(3)
    t[[k for k in range(3) if k != pe_axis]] = trans
    A = np.eye(4)
    A[:3, :3] = R
    A[:3, 3] = t + c - R @ c
    return A


def _pe_pair_rigid_grads(rot, center, pe_axis, g_rot, g_shift):
    """Gradients in the rotation vector and the cross-PE translation of
    ``_pe_pair_rigid_transform``, from the gradients ``g_rot`` and ``g_shift`` in
    the rotation matrix and the translation of the transform."""
    _, dR = _rotation(rot)
    c = np.asarray(center, dtype=np.float64)
    # the translation of the transform is t + c - R c
    G = g_rot - np.outer(g_shift, c)
    cross = [k for k in range(3) if k != pe_axis]
    return np.array([np.sum(G * dR[k]) for k in range(3)]), g_shift[cross]


class _Adam:
    """Adam (Kingma and Ba, 2015) on a few small parameter arrays, each with
    its own step size. The arrays are updated in place."""

    def __init__(self, params, lrs, *, beta1=0.9, beta2=0.999, eps=1e-8):
        self.params, self.lrs = params, lrs
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads):
        self.t += 1
        c1 = 1 - self.beta1**self.t
        c2 = math.sqrt(1 - self.beta2**self.t)
        for p, g, lr, m, v in zip(self.params, grads, self.lrs, self.m, self.v):
            m += (1 - self.beta1) * (g - m)
            v *= self.beta2
            v += (1 - self.beta2) * g * g
            p -= (lr / c1) * m / (np.sqrt(v) / c2 + self.eps)


# -- one level, all levels ---------------------------------------------------


def _run_level(
    field_lv,
    lr_lv,
    rl_lv,
    pe_axis,
    n_steps,
    sigma_cross,
    sigma_pe,
    max_step,
    *,
    momentum,
    patience,
    denoise_every=10,
    motion=None,
    device="cpu",
):
    """Fluid-regularized gradient descent on the CDF-SSD of one level.

    ``field_lv``: float32 field of the level, original orientation; ``lr_lv``,
    ``rl_lv``: the level's images (float32). ``motion``: for a rigid motion
    of the PE- image estimated with the field (see ``fluid_refine``), a dict
    with the rotation vector ``rot`` and the cross-PE translation ``trans``
    (both updated in place), the ``center`` they rotate about, the PE- volume
    ``vol`` they move and its voxel size ``spacing``, the voxel size ``step``
    and first voxel center ``origin`` of the level's grid, and the optimizer
    ``opt`` that steps the two parameters.

    The step direction is a heavy-ball average of the gradients,
    ``m <- momentum * m + g``, carried across the denoise steps. The level
    runs until the SSD has not improved by ``TUNE["s4_tol"]`` (relative) for
    ``patience`` steps, and at most ``TUNE["s4_max_scale"]`` times the schedule's
    ``n_steps``: the number of steps is set by convergence.

    On the CPU the field does not depend on the thread count. With
    ``device="webgpu"`` every step of a level without motion runs on the GPU
    and the result agrees with the CPU's to rounding, amplified by the
    iteration. Returns (field, diagnostics)."""
    ndim = field_lv.ndim
    pe = _check_pe_axis(pe_axis)
    a_pe = np.ascontiguousarray(np.moveaxis(lr_lv, pe, -1), dtype=np.float32)
    b_pe = np.ascontiguousarray(np.moveaxis(rl_lv, pe, -1), dtype=np.float32)
    u = np.array(np.moveaxis(field_lv, pe, -1), dtype=np.float32, order="C")
    # position, PE last, of each original axis: the smoothing and the denoise
    # visit the axes in the original order (the intermediate rounding makes
    # the order part of the result)
    pos = [ndim - 1 if k == pe else k - (k > pe) for k in range(ndim)]
    sig = [sigma_cross] * ndim
    sig[ndim - 1] = sigma_pe
    pm_axes = [pos[k] for k in range(ndim) if k != pe]
    # Edge scale of the denoise: the noise of the field's gradients across PE
    # (``_cross_pe_grad_std`` leaves out the last axis, so PE goes there first).
    delta = max(TUNE["pm_tau"] * _cross_pe_grad_std(np.moveaxis(field_lv, pe, -1)), 0.05)

    max_steps = int(n_steps * TUNE["s4_max_scale"])
    t0 = time.time()
    fs = _FluidSSD(a_pe, b_pe=None if motion is not None else b_pe)

    if device == "webgpu" and motion is None:
        u, ssd0, ssd_last, nit = sucor_webgpu.run_level(
            fs.cdf_a,
            fs.cdf_b,
            u,
            sigmas=sig,
            order=pos,
            denoise_axes=pm_axes,
            delta=delta,
            max_step=max_step,
            max_steps=max_steps,
            momentum=momentum,
            patience=patience,
            tol=TUNE["s4_tol"],
            denoise_every=denoise_every,
            denoise_iters=TUNE["pm_iters"],
        )
    else:
        ssd0 = ssd_last = None
        nit = 0
        m_acc = None
        best_ssd, since_best = float("inf"), 0
        for step in range(max_steps):
            if motion is None:
                ssd_last, g = fs.value_grad(u)
            else:
                A = _pe_pair_rigid_transform(
                    motion["rot"], motion["trans"], motion["center"], pe
                )
                ssd_last, g, g_rot, g_shift = fs.value_grad_motion(
                    u,
                    pe,
                    motion["vol"],
                    A[:3, :3],
                    A[:3, 3],
                    motion["spacing"],
                    motion["step"],
                    motion["origin"],
                )
                motion["opt"].step(
                    _pe_pair_rigid_grads(
                        motion["rot"], motion["center"], pe, g_rot, g_shift
                    )
                )
            if step == 0:
                ssd0 = ssd_last  # the first step's value is the start's

            if m_acc is None:
                m_acc = g
            else:
                m_acc *= np.float32(momentum)
                m_acc += g
            gs = _gaussian_mt(m_acc, sig, order=pos)
            g_max = np.abs(gs).max()
            if g_max > 1e-12:
                gs *= np.float32(max_step) / g_max
            u -= gs
            if (step + 1) % denoise_every == 0:
                u = _pm_denoise(u, pm_axes, delta, n_it=TUNE["pm_iters"])

            nit = step + 1
            if ssd_last < best_ssd * (1.0 - TUNE["s4_tol"]):
                best_ssd, since_best = ssd_last, 0
            else:
                since_best += 1
            if since_best >= patience:
                break

    out = np.ascontiguousarray(np.moveaxis(u, -1, pe))
    return out, {
        "ssd0": ssd0,
        "ssd": ssd_last,
        "nit": nit,
        "max_steps": max_steps,
        "early_stop": nit < max_steps,
        "dt": time.time() - t0,
    }


def _remove_folds(u, pe_axis, *, bound=None, max_iter=500):
    """Least-squares projection of ``u`` onto
    ``{|u[i + 1] - u[i]| <= bound along PE}``.

    The forward-difference bound makes the voxel-center maps x +/- u monotone,
    and so (their averages) the edge maps of ``field_jacobian``: J and 2 - J
    are both >= 1 - bound. Each PE line is projected on its own, exactly: with
    v = u + bound * i the lower bound says v is non-decreasing (isotonic
    regression, pool-adjacent-violators), likewise the upper bound for
    u - bound * i, and Dykstra's alternation gives the projection onto both.
    It changes the field only around the violations and keeps every line's
    mean. Lines without a violation, in practice nearly all, are returned
    untouched. Returns (field, number of lines changed)."""
    c = (1.0 - FOLD_EPS) if bound is None else float(bound)
    up = np.moveaxis(u, pe_axis, -1)
    n = up.shape[-1]
    tol = 1e-5  # float32 round-off of a projected field
    bad = (np.abs(np.diff(up, axis=-1)) > c + tol).any(axis=-1)
    if not bad.any():
        return u, 0
    out = np.moveaxis(u.copy(), pe_axis, -1)  # view on the copy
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
        else:  # both bounds active on this line: Dykstra
            p = np.zeros(n)
            q = np.zeros(n)
            for _ in range(max_iter):
                a = isotonic_regression(y + p + ramp).x - ramp
                p = y + p - a
                y_new = ramp - isotonic_regression(ramp - (a + q)).x
                q = a + q - y_new
                moved = np.abs(y_new - y).max()
                y = y_new
                if moved < 1e-7 and np.abs(np.diff(y)).max() <= c + 1e-9:
                    break
        worst = np.abs(np.diff(y)).max()
        if worst > c + 1e-9:
            # the alternation ended before it converged: shrink the line about
            # its mean until the bound holds
            m = y.mean()
            y = m + (y - m) * (c / worst)
        # float32 round-off of the field must not put a difference back over
        # the bound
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

    Heavy-ball gradient descent on the sum of squared differences between the two corrected
    images. Each step is smoothed by an anisotropic Gaussian (fluid regularisation), and the
    field is denoised every ``denoise_every`` steps. Each level runs until the difference stops
    improving.

    Parameters
    ----------
    plus_np, minus_np : 3-D arrays in original orientation.
    init_field : 3-D displacement field, original orientation, in voxels.
    pe_axis : int, the phase-encoding axis.
    voxel_sizes : (vx, vy, vz) in mm.
    schedule : the levels (default: TUNE["schedule"] or FLUID_SCHEDULE, scaled by the
        TUNE["s4_*"] values; a schedule given here is used as it is).
    device : "cpu" or "webgpu": where the levels without motion run.
    denoise_every : the field is denoised (``_pm_denoise``) every this many steps of a level.
    momentum, patience : the optimiser of each level (``_run_level``).
    project : remove folds from the final field, |du/dPE| <= 1 - FOLD_EPS
        (``_remove_folds``).
    joint_motion : None, or {"centre": head centre in world mm} to estimate a rigid motion of
        ``minus_np`` together with the field at every level (Stage 0). It is returned as
        info["joint_A"]; the aligned image is minus(A x). These levels run on the CPU.

    Returns (field, info); info["fold_lines"] is the number of PE lines changed in removing
    folds.
    """
    stage4 = schedule is None                      # Stage 4 proper (Stage 0 passes its own levels)
    voxel_size = _float_voxel_sizes(voxel_sizes)
    device = resolve_device(device)
    if schedule is None:
        schedule = TUNE["schedule"] or FLUID_SCHEDULE
    if momentum is _DEFAULT or momentum is None:
        momentum = STAGE4_MOMENTUM
    patience = STAGE4_PATIENCE if patience is None else int(patience)
    data_plus, data_minus = plus_np, minus_np
    motion_center = None if joint_motion is None else joint_motion["centre"]
    shape = data_plus.shape
    pe = _check_pe_axis(pe_axis)

    sf = 100.0 / (0.5 * (float(data_plus.mean()) + float(data_minus.mean())))
    lr_sc = (data_plus * sf).astype(np.float32)
    rl_sc = (data_minus * sf).astype(np.float32)

    # C order: the block averages below sum in memory order, so the layout is
    # part of the result
    field = np.ascontiguousarray(init_field, dtype=np.float32)
    levels = []
    t_start = time.time()
    joint = motion_center is not None
    if joint:
        th_rot, th_trans = np.zeros(3), np.zeros(2)

    for lvl, params in enumerate(schedule):
        ss, fwhm, n_steps, sig_c, sig_pe, max_step = params
        if stage4:
            fwhm = fwhm * TUNE["s4_fwhm"]
            sig_c, sig_pe, max_step = sig_c * TUNE["s4_sigma"], sig_pe * TUNE["s4_sigma"], max_step * TUNE["s4_step"]
            sig_pe = max(sig_pe, STAGE4_PE_SIGMA_MIN)
        vox_ss = [v * ss for v in voxel_size]
        lr_lv = _smooth(_block_sub(lr_sc, ss), fwhm, vox_ss)
        rl_lv = _smooth(_block_sub(rl_sc, ss), fwhm, vox_ss)

        field_lv = _smooth(_block_sub(field, ss), fwhm, vox_ss) / ss

        motion = None
        if joint:
            # The PE- image is interpolated (trilinear) from the full grid,
            # not from the level's: at zero motion a subsampled level's voxel
            # centers lie midway between full-grid voxels, where the smoothing
            # that interpolation adds is stationary. On the level's own grid
            # that smoothing is zero at zero motion and grows with the shift,
            # so the SSD has a local maximum there and a motion-free pair
            # reports a spurious rotation.
            motion = {
                "rot": th_rot,
                "trans": th_trans,
                "center": motion_center,
                "vol": rl_lv if ss == 1 else _smooth(rl_sc, fwhm, voxel_size),
                "spacing": voxel_size,
                # world coordinates (mm) of the level's voxel centers
                "step": vox_ss,
                "origin": [(ss - 1) / 2.0 * v for v in voxel_size],
                # Adam restarts at every level
                "opt": _Adam(
                    [th_rot, th_trans], [JOINT_LR_ROT * ss, JOINT_LR_TRANS * ss]
                ),
            }
        field_lv, info = _run_level(
            field_lv,
            lr_lv,
            rl_lv,
            pe,
            n_steps,
            sig_c,
            sig_pe,
            max_step,
            momentum=momentum,
            patience=patience,
            denoise_every=denoise_every,
            motion=motion,
            device=device,
        )
        info.update(level=lvl + 1, ss=ss, fwhm=fwhm)
        levels.append(info)

        if verbose:
            es = " STOP" if info["early_stop"] else ""
            print(
                f"  [{lvl + 1}/{len(schedule)}] ss={ss} fwhm={fwhm:.0f} "
                f"ssd {info['ssd0']:.1f}->{info['ssd']:.1f} "
                f"iter={info['nit']}/{info['max_steps']}{es} dt={info['dt']:.1f}s"
            )

        field = _upsample(field_lv, shape, ss) * ss if ss > 1 else field_lv

    fold_lines = 0
    if project:  # after the last upsampling
        field, fold_lines = _remove_folds(field, pe)
    out = {
        "levels": levels,
        "total_time": time.time() - t_start,
        "fold_lines": fold_lines,
        "total_iter": sum(lv["nit"] for lv in levels),
        "final_ssd": levels[-1]["ssd"],
    }
    if joint:
        out["joint_A"] = _pe_pair_rigid_transform(th_rot, th_trans, motion_center, pe)
    return field, out


# ============================================================================
# Stage 0: inter-arm motion
#
# Susceptibility displacement is odd under a PE-polarity flip, while bulk
# subject motion between the two runs is even. The shared-field model can
# represent only the odd part, so motion between the acquisitions would be
# read by the transport step as spurious displacement.
# ============================================================================


def _head_mask(vol):
    return vol > 0.075 * np.percentile(vol, 99)


def _voxel_affine(A, voxel_size):
    """The world (mm) affine ``A`` as an affine between voxel coordinates of
    a grid with ``voxel_size``."""
    aff = np.diag([float(v) for v in voxel_size] + [1.0])
    return np.linalg.inv(aff) @ np.asarray(A, np.float64) @ aff


def _apply_world_affine(vol, A, ref_shape, voxel_size, *, order=None):
    """Resample ``vol`` through world affine ``A`` onto the ``ref_shape`` grid
    (pullback: out(x) = vol(A x), zero outside).

    ``order`` is the spline order; cubic overshoot below zero is clipped,
    since the transport stages need non-negative images."""
    order = ARM_RESAMPLE_ORDER if order is None else int(order)
    M = _voxel_affine(A, voxel_size)
    out = affine_transform(
        np.asarray(vol, np.float32),
        M[:3, :3],
        offset=M[:3, 3],
        output_shape=tuple(ref_shape),
        order=order,
        mode="grid-constant",
        cval=0.0,
    )
    return np.maximum(out, 0.0, out=out) if order > 1 else out


def _field_in_moving_frame(field, A, voxel_size):
    """The field (PE+ frame) resampled into the PE- arm's own frame.

    The aligned PE- arm is ``b(A x)``, so the PE- point ``y`` is the PE+ point
    ``A^-1 y``. The field is a scalar that moves with the head, and each arm
    displaces it along its own PE axis, so it is sampled and not rotated.
    Cubic B-spline, edge values extended past the field of view."""
    Minv = np.linalg.inv(_voxel_affine(A, voxel_size))
    return affine_transform(
        np.asarray(field, np.float64),
        Minv[:3, :3],
        offset=Minv[:3, 3],
        output_shape=field.shape,
        order=3,
        mode="nearest",
    )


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
    grid = img.shape[:3]
    vols = img.reshape(*grid, -1)
    out = np.empty(vols.shape, dtype=img.dtype)
    for k in range(vols.shape[-1]):
        out[..., k] = _apply_world_affine(vols[..., k], A, grid, voxel_sizes, order=3)
    return out.reshape(img.shape)


def _rigid_size(A, center=None):
    """(translation in mm, rotation in degrees) of a world rigid transform.

    Measures translation at ``center`` (the head centroid) when provided, so
    rotation about the head does not inflate the translation.
    """
    if center is None:
        t = float(np.linalg.norm(A[:3, 3]))
    else:
        c = np.asarray(center, dtype=np.float64)
        t = float(np.linalg.norm(A[:3, :3] @ c + A[:3, 3] - c))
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
    motion, so what remains between the two corrected images identifies it.

    ``tol_mm``, ``tol_deg``: motion below both is not removed. ``momentum``: of the optimiser
    (default ``STAGE0_MOMENTUM``).

    Returns (A, diag). ``A`` is the 4x4 world transform, with the aligned image being
    minus(A x), or None when the motion is below the tolerances. ``diag`` has the translation
    (mm) and rotation (degrees) found."""
    if voxel_sizes is None:
        voxel_sizes = [1.25, 1.25, 1.25]
    voxel_size = _float_voxel_sizes(voxel_sizes)
    device = resolve_device(device)
    if momentum is _DEFAULT or momentum is None:
        momentum = STAGE0_MOMENTUM
    data_plus, data_minus = a_raw, b_raw
    pe = _check_pe_axis(pe_axis)
    a = np.clip(np.asarray(data_plus, np.float64), 0.0, None)
    b = np.clip(np.asarray(data_minus, np.float64), 0.0, None)
    head = _head_mask(a)
    if head.any():
        c_head = np.argwhere(head).mean(0)
    else:  # no signal to find the head in: the middle of the grid
        c_head = (np.array(a.shape) - 1) / 2.0
    c_head = c_head * np.asarray(voxel_size, float)
    _, info = fluid_refine(
        a, b, np.zeros_like(a), pe, voxel_size,
        schedule=list(FLUID_SCHEDULE[:2]),         # given, so used as it is (its own PE sigma)
        momentum=momentum, project=False, joint_motion={"centre": c_head},
        device=device, verbose=verbose,
    )
    A = np.asarray(info["joint_A"], np.float64)
    tot_mm, tot_deg = _rigid_size(A, c_head)
    diag = {
        "total_trans_mm": tot_mm,
        "total_rot_deg": tot_deg,
        "affine": A.tolist(),
    }
    if tot_mm < tol_mm and tot_deg < tol_deg:
        diag["affine"] = None
        return None, diag
    return A, diag


# ============================================================================
# Stage 1: inter-arm gain
# ============================================================================


def _block_mean(vol, ds):
    """Block-average by an integer factor, padding trailing faces with edge values."""
    if ds <= 1:
        return vol
    pads = [(0, (ds - s % ds) % ds) for s in vol.shape[:3]]
    if any(p[1] for p in pads):
        vol = np.pad(vol, pads, mode="edge")
    a, b, c = vol.shape[:3]
    return vol.reshape(a // ds, ds, b // ds, ds, c // ds, ds).mean(
        axis=(1, 3, 5)
    )


def _smooth_log_ratio(ca, cb, voxel_size, fwhm_mm):
    """Head-masked, normalized-convolution smoothing of log(ca / cb), tapered
    to 0 outside the head."""
    m = binary_erosion(_head_mask(0.5 * (ca + cb)), iterations=3)
    sig = [_fwhm_to_sigma(fwhm_mm) / float(v) for v in voxel_size]
    lr = np.where(m, np.log(np.maximum(ca, 1e-6) / np.maximum(cb, 1e-6)), 0.0)
    den = gaussian_filter(m.astype(np.float64), sig)
    g = gaussian_filter(lr, sig) / np.maximum(den, 1e-3)
    return g * np.clip(den / 0.2, 0.0, 1.0)


@_with_thread_context
def estimate_arm_gain(a_raw, b_raw, pe_axis=0, voxel_sizes=None, fwhm_mm=24.0,
                      downsample=2, device="cpu", tau_charb=1.5, denoise_every=10,
                      stage4_momentum=_DEFAULT, refine=True):
    """Stage 1: the smooth intensity ratio between the PE+ and PE- images, as log(g+/g-).

    The two images are separate acquisitions, so their coil sensitivity profiles (receive and,
    at 7 T, transmit) differ smoothly with head position. Stage 2 scales every PE line to the
    same sum and would read an intensity gradient along PE as a slowly growing displacement.
    Within one line the two cannot be told apart. A smoothed, refined correction does not
    reproduce that displacement, though, and the smooth ratio of the pair it corrects recovers
    the gain. That correction (Stages 2-5) is run once on block-averaged images: the gain is far
    smoother than the grid, and this costs a fraction of the full-resolution run.

    ``tau_charb``, ``denoise_every``, ``stage4_momentum``: as in sucor(), for that inner
    correction (its Stage 4 patience is the default).
    """
    if TUNE["gain_fwhm"] is not None:
        fwhm_mm = TUNE["gain_fwhm"]
    if voxel_sizes is None:
        voxel_sizes = [1.25, 1.25, 1.25]
    voxel_size = _float_voxel_sizes(voxel_sizes)
    device = resolve_device(device)
    data_plus, data_minus = a_raw, b_raw
    pe = _check_pe_axis(pe_axis)
    ds = max(1, int(downsample))
    a_ds, b_ds = _block_mean(data_plus, ds), _block_mean(data_minus, ds)
    vox_ds = [float(v) * ds for v in voxel_size]
    field, _ = _estimate_field(
        np.asarray(a_ds, np.float64),
        np.asarray(b_ds, np.float64),
        pe,
        vox_ds,
        tau_charb=tau_charb,
        denoise_every=denoise_every,
        refine=refine,
        momentum=stage4_momentum,
        patience=None,
        device=device,
        verbose=False,
    )
    ca = _apply_field_to_data(a_ds, field, pe, +1)
    cb = _apply_field_to_data(b_ds, field, pe, -1)
    g = _smooth_log_ratio(
        np.asarray(ca, np.float64), np.asarray(cb, np.float64), vox_ds, fwhm_mm
    )
    if ds > 1:
        # back onto the full grid, each coarse voxel at the center of its block
        g = zoom(g, ds, order=1, mode="nearest", grid_mode=True)
        g = g[tuple(slice(n) for n in data_plus.shape)]
    head = _head_mask(data_plus + data_minus)
    return g, {"rms_log_gain": float(np.sqrt(np.mean(g[head] ** 2))),
               "fwhm_mm": fwhm_mm, "downsample": ds}


# ============================================================================
# Stage 5: correction
# ============================================================================

#: Interpolation of the CDF along PE: (weights of a field, pullback with them).
_INTERPOLATORS = {
    "linear": (_linear_weights, _pullback_batch),
    "cubic": (_cubic_weights, _pullback_batch_cubic),
}


def _check_pe_axis(pe_axis):
    """Validate that ``pe_axis`` is a spatial voxel axis (0, 1, or 2)."""
    if isinstance(pe_axis, bool) or not isinstance(pe_axis, (int, np.integer)):
        raise TypeError(f"pe_axis must be an int (0, 1 or 2), not {pe_axis!r}")
    pe = int(pe_axis)
    if pe not in (0, 1, 2):
        raise ValueError(f"pe_axis must be 0, 1 or 2, not {pe_axis!r}")
    return pe


def _check_interpolation(interpolation):
    if interpolation not in _INTERPOLATORS:
        raise ValueError(
            f"interpolation must be 'linear' or 'cubic', not {interpolation!r}"
        )


def _pe_last(field, pe_axis):
    """``field`` as float64 with the PE axis last."""
    return np.moveaxis(np.asarray(field, np.float64), pe_axis, -1)


def _jacobian_pe_last(field_pe_last):
    """Voxel-centerd Jacobian of the PE+ pullback, with the edge
    discretization of ``_pullback_batch``."""
    n = field_pe_last.shape[-1]
    u_edges = _edges_from_field(field_pe_last.reshape(-1, n))
    return (1.0 + np.diff(u_edges, axis=1)).reshape(field_pe_last.shape)


def _inverse_mapped_width(mapped_edges, n):
    """1 / width of every voxel after its two edges are mapped (and kept inside
    the field of view), and 0 where that width is zero. Multiplying a
    sum-conserving pullback by it removes the Jacobian factor: each output
    voxel is then the mean of the signal over the interval it is drawn from,
    in place of the sum."""
    width = np.abs(np.diff(np.clip(mapped_edges, -0.5, n - 0.5), axis=1))
    return np.divide(1.0, width, out=np.zeros_like(width), where=width > 1e-9)


def _apply_weights_to_volume(
    vol, pe_axis, weights, pullback, out_dtype, *, inverse_width=None
):
    """CDF pullback of one 3-D volume (float64 internally, ``out_dtype`` out)
    with an arm's interpolation ``weights``. If ``inverse_width``
    (``_inverse_mapped_width``) is given, the result is multiplied by it, which
    leaves out the Jacobian factor."""
    a = np.ascontiguousarray(np.moveaxis(vol, pe_axis, -1), dtype=np.float64)
    c_lines = pullback(a.reshape(-1, a.shape[-1]), None, weights=weights)
    if inverse_width is not None:
        c_lines *= inverse_width
    out = np.moveaxis(c_lines.reshape(a.shape), -1, pe_axis)
    if np.issubdtype(out_dtype, np.integer):
        info = np.iinfo(out_dtype)
        out = np.clip(np.rint(out), info.min, info.max)
    return out.astype(out_dtype, copy=False)


def _num_workers(n_voxels_3d, num_threads):
    """Thread count for the 4-D pullback: ``num_threads`` if given, else SUCOR's thread count,
    limited to 8 unless the user asked for a number (``configure_threads(n)`` or
    SUCOR_N_CPUS), and few enough that the float64 working sets (about 32 bytes per voxel each)
    fit in the available memory."""
    n = _resolve_num_threads(num_threads)
    if num_threads is None and not (_THREADS_SET.get("requested") or _requested_cpus()):
        n = min(8, n)
    avail = _available_memory_gb() * 1024 ** 3
    per_worker = n_voxels_3d * 8 * 4
    return max(1, min(n, int(0.7 * avail // max(per_worker, 1))))


def _apply_field_to_data(
    data,
    field_pe_last,
    pe_axis,
    sign,
    *,
    interpolation="linear",
    num_threads=None,
    jacobian_modulation=True,
    out_dtype=None,
):
    """Apply one 3-D field to a volume or to every volume of a series.

    ``sign``: +1 for data acquired with the PE+ polarity, -1 for PE-. The
    interpolation weights are computed once; volumes run in parallel threads
    (NumPy releases the GIL in the pullback). ``jacobian_modulation=False``
    leaves out the Jacobian factor (``_inverse_mapped_width``). When
    ``out_dtype`` is None, integer inputs are promoted to float in the output
    (``np.result_type(data.dtype, np.float32)``) so Jacobian modulation never
    rounds or clips full-range scanner data, without upcasting the input array."""
    get_weights, pullback = _INTERPOLATORS[interpolation]
    target_dtype = (
        np.result_type(data.dtype, np.float32)
        if out_dtype is None
        else np.dtype(out_dtype)
    )
    n = field_pe_last.shape[-1]
    u_edges = _edges_from_field(field_pe_last.reshape(-1, n))
    mapped_edges = _pe_edges(n)[None, :] + sign * u_edges
    weights = get_weights(mapped_edges)
    inverse_width = (
        None if jacobian_modulation else _inverse_mapped_width(mapped_edges, n)
    )
    if data.ndim == 3:
        return _apply_weights_to_volume(
            data, pe_axis, weights, pullback, target_dtype, inverse_width=inverse_width
        )
    out = np.empty(data.shape, dtype=target_dtype)

    def job(v):
        out[..., v] = _apply_weights_to_volume(
            data[..., v],
            pe_axis,
            weights,
            pullback,
            target_dtype,
            inverse_width=inverse_width,
        )

    n_workers = _num_workers(int(np.prod(data.shape[:3])), num_threads)
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        list(ex.map(job, range(data.shape[-1])))
    return out


def apply_field(
    data,
    field,
    *,
    pe_axis=0,
    pe_direction="plus",
    interpolation="linear",
    num_threads=None,
    jacobian_modulation=True,
):
    """Correct EPI data with a SUCOR displacement field.

    Mass-conserving pullback of the cumulative sum along PE:
    ``corrected(x) = data(x + s u(x)) |1 + s du/dx|`` with ``s = +1`` for data
    acquired with the PE+ polarity and ``s = -1`` for PE-. The pullback with
    the opposite sign is its (approximate) inverse, so
    ``apply_field(image, field, pe_direction="minus")`` simulates the PE+
    distortion of an undistorted ``image``.

    Parameters
    ----------
    data : ndarray, shape (X, Y, Z) or (X, Y, Z, T)
        EPI data, on the same grid as ``field``.
    field : ndarray, shape (X, Y, Z)
        Displacement along PE, in voxels (as returned by ``sucor``).
    pe_axis : int, optional
        Phase-encoding axis of the voxel array.
    pe_direction : {'plus', 'minus'}, optional
        PE polarity of ``data`` relative to the field.
    interpolation : {'linear', 'cubic'}, optional
        Interpolation of the cumulative sum along PE: linear, or a monotone
        cubic that is sharper. Both conserve the sum along each line and give
        non-negative output.
    num_threads : int, optional
        Threads for 4-D data. Default: the usable CPUs (at most 8). Negative
        values count back from the number of CPUs.
    jacobian_modulation : bool, optional
        Keep the Jacobian factor ``|1 + s du/dx|``, which conserves the signal
        sum along each PE line. This is right for spin-echo EPI. In
        gradient-echo data such as BOLD the signal of a voxel also depends on
        the dephasing within it, so the sum is not conserved: with False each
        output voxel is the mean of the signal over the interval it is drawn
        from.

    Returns
    -------
    corrected : ndarray
        Same shape as ``data``, with floating-point dtype
        (``np.result_type(data.dtype, np.float32)``).

    See Also
    --------
    sucor, rescale_field, field_jacobian
    """
    if pe_direction not in ("plus", "minus"):
        raise ValueError(
            f"pe_direction must be 'plus' or 'minus', not {pe_direction!r}"
        )
    _check_interpolation(interpolation)
    data = np.asarray(data)
    if data.shape[:3] != np.shape(field):
        raise ValueError(f"data {data.shape} and field {np.shape(field)} differ")
    pe = _check_pe_axis(pe_axis)
    return _apply_field_to_data(
        data,
        _pe_last(field, pe),
        pe,
        +1 if pe_direction == "plus" else -1,
        interpolation=interpolation,
        num_threads=num_threads,
        jacobian_modulation=jacobian_modulation,
    )


def rescale_field(field, scale, *, pe_axis=0):
    """Rescale a SUCOR field for data with another EPI readout time.

    The displacement in voxels is proportional to the total readout time of
    the EPI acquisition. A field estimated from one acquisition (e.g. a
    spin-echo fieldmap pair) corrects another one on the same grid (e.g. a
    BOLD series) after multiplication by the ratio of their total readout
    times. The rescaled field is projected onto ``|du/dPE| <= 0.99`` again, so
    that it stays invertible.

    Parameters
    ----------
    field : ndarray, shape (X, Y, Z)
        Displacement along PE, in voxels (as returned by ``sucor``).
    scale : float
        Total readout time of the data the field will be applied to, divided
        by that of the pair it was estimated from.
    pe_axis : int, optional
        Phase-encoding axis of the voxel array.

    Returns
    -------
    rescaled : ndarray, shape (X, Y, Z)
        The field for ``apply_field``.

    See Also
    --------
    sucor, apply_field
    """
    pe = _check_pe_axis(pe_axis)
    rescaled, _ = _remove_folds(_pe_last(field, pe) * scale, -1)
    return np.moveaxis(rescaled, -1, pe)


def field_jacobian(field, *, pe_axis=0):
    """Jacobian ``1 + du/dx_PE`` of the PE+ correction.

    Uses the edge discretization of the pullback. Values <= 0 mark folding;
    the PE- Jacobian is ``2 - J``.

    Parameters
    ----------
    field : ndarray, shape (X, Y, Z)
        Displacement along PE, in voxels.
    pe_axis : int, optional
        Phase-encoding axis of the voxel array.

    Returns
    -------
    jacobian : ndarray, shape (X, Y, Z)
        Jacobian of the PE+ correction at each voxel.

    See Also
    --------
    sucor, apply_field
    """
    pe = _check_pe_axis(pe_axis)
    return np.moveaxis(_jacobian_pe_last(_pe_last(field, pe)), -1, pe)


def compute_jacobian_map(field_pe_last, n=None):
    """1 + du/dPE of the PE+ correction at every voxel, for a field with PE as the last axis
    (``n``, the length of a PE line, is not needed and kept for older callers)."""
    return _jacobian_pe_last(np.asarray(field_pe_last, np.float64))


def _apply_field_to_4d(plus_full, minus_full, field_pe_last, pe_axis, n=None, edges=None, *,
                       verbose=False, resample="linear", device=None, jacobian_modulation=True):
    """Stage 5 on both images: the field (PE last) applied to ``plus_full`` with sign +1 and to
    ``minus_full`` with sign -1. Either may be None. ``n``, ``edges`` and ``device`` are not
    needed and kept for older callers."""
    kw = {"interpolation": resample, "jacobian_modulation": jacobian_modulation}
    out = []
    for data, sign in ((plus_full, +1), (minus_full, -1)):
        out.append(None if data is None else
                   _apply_field_to_data(np.asarray(data), field_pe_last, pe_axis, sign, **kw))
    return tuple(out)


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

    if verbose:
        print("Stage 2: column-wise OT …")
    t0 = time.time()
    field0_lines, _, valid = compute_column_ot(a.reshape(-1, n), b.reshape(-1, n))
    field0 = field0_lines.reshape(a.shape)
    valid_field = np.broadcast_to(valid.reshape(a.shape[:-1])[..., None], field0.shape).copy()
    if verbose:
        print(f"  {time.time()-t0:.1f}s")

    # Stage 3: smooth the transport field while keeping its sharp edges at air-tissue
    # boundaries. Lines without a transport estimate are filled from their neighbours.
    if verbose:
        print("Stage 3: Charbonnier regularisation …")
    t0 = time.time()
    field = fast_charbonnier(field0, valid_field, tau=tau_charb, n_artur=TUNE["s3_artur"],
                             verbose=verbose)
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


@_with_thread_context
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
    device : "cpu" (default), "webgpu" or "auto"
        Where Stage 4 runs: on the CPU, or on a GPU through WebGPU, which needs the ``wgpu``
        package (any GPU with a Vulkan, Metal or Direct3D 12 driver). "auto" takes the GPU where
        one is found, else the CPU. The other stages always run on the CPU. On the CPU the field
        does not depend on the thread count. On a GPU it is close to the CPU's but not
        identical: rounding differences grow over the iterations.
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
        Momentum of Stage 4's optimiser (default ``STAGE4_MOMENTUM``, 0.95; see ``_run_level``).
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
    _check_interpolation(resample)
    if stage4_momentum is _DEFAULT:
        stage4_momentum = STAGE4_MOMENTUM
    if stage4_momentum is None or not 0.0 <= stage4_momentum < 1.0:
        raise ValueError(f"stage4_momentum must be in [0, 1), not {stage4_momentum!r}")
    _reject_unknown_tune_keys()
    device = resolve_device(device)                # "auto": WebGPU where there is a GPU, else CPU
    if verbose and device == "webgpu":
        print(f"Stage 4 on WebGPU: {sucor_webgpu._STATE.get('adapter', 'unknown adapter')}")
    t_total = time.time()
    if voxel_sizes is None:
        voxel_sizes = [1.25, 1.25, 1.25]
    voxel_sizes = _float_voxel_sizes(voxel_sizes)

    # Keep inputs in their native dtype in memory; only the b0 volumes are promoted to
    # float64 for field estimation, and Stage 5 writes directly into a floating-point output.
    a_full = np.asarray(img_plus)
    b_full = np.asarray(img_minus)
    a_raw = np.asarray(a_full[..., b0_index] if a_full.ndim == 4 else a_full, dtype=np.float64)
    b_raw = np.asarray(b_full[..., b0_index] if b_full.ndim == 4 else b_full, dtype=np.float64)
    pe = _check_pe_axis(pe_axis)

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
            tau_charb=tau_charb, denoise_every=denoise_every, stage4_momentum=stage4_momentum,
            refine=refine)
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
    if info_out is not None:
        info_out["field_scale"] = float(field_scale)
    if field_scale != 1.0:
        if info_out is not None:
            f_unscaled = field if refine else _remove_folds(field, -1)[0]
            info_out["field_unscaled"] = np.moveaxis(f_unscaled, -1, pe)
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
            jm = compute_jacobian_map(np.moveaxis(fm, pe, -1))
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
    apply_kw = {"resample": resample, "jacobian_modulation": jacobian_modulation}
    if field_minus is field:
        corrected_plus, corrected_minus = _apply_field_to_4d(tgt_plus, tgt_minus, field, pe, **apply_kw)
    else:
        corrected_plus, _ = (
            _apply_field_to_4d(tgt_plus, None, field, pe, **apply_kw)
            if tgt_plus is not None else (None, None)
        )
        _, corrected_minus = (
            _apply_field_to_4d(None, tgt_minus, field_minus, pe, **apply_kw)
            if tgt_minus is not None else (None, None)
        )
    jacobian_pe_last = compute_jacobian_map(field)
    if verbose:
        n_fold = int((jacobian_pe_last <= 0).sum())
        pct_fold = 100.0 * n_fold / jacobian_pe_last.size
        print(f"  {time.time()-t0:.1f}s")
        print(f"  Jacobian: min={jacobian_pe_last.min():.2f}, "
              f"max={jacobian_pe_last.max():.2f}, "
              f"folded={pct_fold:.3f}% ({n_fold} voxels)")
        print(f"Total: {time.time()-t_total:.1f}s")

    return corrected_plus, corrected_minus, np.moveaxis(field, -1, pe), np.moveaxis(jacobian_pe_last, -1, pe)


def sucor_bold(
    bold,
    fmap_plus,
    fmap_minus,
    pe_axis=0,
    bold_pe_direction="plus",
    voxel_sizes=None,
    field_scale=1.0,
    jacobian_modulation=False,
    info_out=None,
    **kw,
):
    """Susceptibility distortion correction of an fMRI BOLD series.

    Estimates the displacement field from an opposite-PE spin-echo fieldmap pair
    (``fmap_plus``, ``fmap_minus``) and applies it directly to ``bold``, handling
    PE polarity (including the Stage-0 PE- frame field when
    ``bold_pe_direction='minus'``), readout-time rescaling, and gradient-echo
    Jacobian omission in one call.

    Returns ``(corrected_bold, field, jacobian)``, where ``field`` and
    ``jacobian`` are in the frame of ``bold_pe_direction``.
    """
    if bold_pe_direction not in ("plus", "minus"):
        raise ValueError(
            f"bold_pe_direction must be 'plus' or 'minus', not {bold_pe_direction!r}"
        )
    bold_arr = np.asarray(bold)
    fplus_arr = np.asarray(fmap_plus)
    if bold_arr.ndim not in (3, 4):
        raise ValueError("bold must be 3-D or 4-D")
    if bold_arr.shape[:3] != fplus_arr.shape[:3]:
        raise ValueError(
            f"bold {bold_arr.shape[:3]} and fmap_plus {fplus_arr.shape[:3]} "
            "are on different grids"
        )
    pe = _check_pe_axis(pe_axis)
    info = info_out if info_out is not None else {}
    c_plus, c_minus, field, jacobian = sucor(
        fmap_plus,
        fmap_minus,
        pe_axis=pe,
        voxel_sizes=voxel_sizes,
        apply_plus=bold_arr if bold_pe_direction == "plus" else None,
        apply_minus=bold_arr if bold_pe_direction == "minus" else None,
        field_scale=field_scale,
        jacobian_modulation=jacobian_modulation,
        info_out=info,
        **kw,
    )
    info["field_plus"] = field
    if bold_pe_direction == "minus":
        saved_field = info.get("field_minus", field)
        fm_pe_last = np.moveaxis(np.asarray(saved_field, dtype=np.float64), pe, -1)
        saved_jac = 2.0 - np.moveaxis(compute_jacobian_map(fm_pe_last), -1, pe)
        return c_minus, saved_field, saved_jac
    return c_plus, field, jacobian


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
    """Run ``sucor()`` on several pairs, in worker processes that share the CPUs.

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
# Observability and uncertainty
# ============================================================================


def field_compression(field, pe_axis=0):
    """Per-voxel one-sided maximum PE gradient magnitude ``max(|u[i+1]-u[i]|, |u[i]-u[i-1]|)``.

    Unlike a 2-voxel central difference, the one-sided maximum matches the exact
    diffeomorphic slope constraint enforced along PE lines (``|du/dPE| <= 0.99``)
    without diluting 1-voxel pile-up transitions. Values approaching 1 mark
    non-invertible signal pile-up where distinct anatomical locations collapse
    into the same voxel.
    """
    pe = _check_pe_axis(pe_axis)
    f = np.moveaxis(np.asarray(field, dtype=np.float64), pe, -1)
    if f.shape[-1] < 2:
        return np.zeros(np.asarray(field).shape, dtype=np.float32)
    diff = np.abs(np.diff(f, axis=-1))
    comp = np.zeros_like(f)
    comp[..., :-1] = np.maximum(comp[..., :-1], diff)
    comp[..., 1:] = np.maximum(comp[..., 1:], diff)
    return np.moveaxis(comp, -1, pe).astype(np.float32)


def _noise_sigma_second_diff(img, mask):
    """Estimate additive Gaussian image noise from slice-axis second differences via MAD."""
    if img.shape[2] < 3:
        return 0.0
    d = img[:, :, :-2] - 2.0 * img[:, :, 1:-1] + img[:, :, 2:]
    v = d[mask[:, :, 1:-1]]
    if v.size < 16:
        return 0.0
    return float(np.median(np.abs(v - np.median(v))) / (0.67448975 * np.sqrt(6.0)))


def estimate_uncertainty(
    data_plus,
    data_minus,
    field=None,
    corr_plus=None,
    corr_minus=None,
    *,
    pe_axis=0,
    voxel_sizes=None,
    n_samples=0,
    noise_sigma=None,
    pileup_threshold=0.85,
    seed=0,
    info=None,
    tau_charb=1.5,
    refine=True,
    align_arms=True,
    harmonize_gain=True,
    denoise_every=10,
    field_scale=1.0,
    device="cpu",
    verbose=False,
):
    """Compute per-voxel observability maps and optional noise-perturbation uncertainty.

    Always returns:
      - ``compression``: float32 one-sided max ``|du/dPE|`` (``field_compression``).
      - ``pileup_mask``: bool array where ``compression >= pileup_threshold``.
      - ``misfit``: float32 smoothed relative residual ``|c+ - c-| / mean(c+, c-)``
        between the corrected opposite-PE b0 volumes on the PE+ grid.

    When ``n_samples >= 2``, estimates additive image noise ``sigma`` (unless
    supplied via ``noise_sigma``), re-runs ``sucor()`` ``n_samples`` times on
    seeded Gaussian noise perturbations of the 3-D b0 pair, and also returns:
      - ``field_sd``: float32 per-voxel displacement standard deviation (voxels,
        ``ddof=1``) across the ``n_samples`` perturbed solves.
      - ``noise_sigma``: float noise standard deviation used for perturbations.
    """
    if n_samples < 0 or n_samples == 1:
        raise ValueError("n_samples must be 0 or at least 2")
    if not (0.0 < float(pileup_threshold) <= 1.0):
        raise ValueError("pileup_threshold must lie in (0, 1]")
    if not field_scale > 0:
        raise ValueError(f"field_scale must be positive, not {field_scale!r}")

    pe = _check_pe_axis(pe_axis)
    a = np.asarray(data_plus[..., 0] if np.ndim(data_plus) == 4 else data_plus, dtype=np.float64)
    b = np.asarray(data_minus[..., 0] if np.ndim(data_minus) == 4 else data_minus, dtype=np.float64)
    if voxel_sizes is None:
        voxel_sizes = [1.25, 1.25, 1.25]

    sucor_kw = dict(
        pe_axis=pe,
        tau_charb=tau_charb,
        refine=refine,
        align_arms=align_arms,
        harmonize_gain=harmonize_gain,
        denoise_every=denoise_every,
        voxel_sizes=voxel_sizes,
        field_scale=field_scale,
        device=device,
        verbose=verbose,
    )

    run_info = dict(info) if info is not None else {}
    if field is None:
        c_p, c_m, field, _ = sucor(a, b, info_out=run_info, **sucor_kw)
        reuse_corr = field_scale == 1.0
    else:
        field = np.asarray(field, dtype=np.float64)
        reuse_corr = (
            corr_plus is not None
            and corr_minus is not None
            and (field_scale == 1.0 or run_info.get("field_scale") == 1.0)
        )
        if reuse_corr:
            c_p = np.asarray(corr_plus[..., 0] if np.ndim(corr_plus) == 4 else corr_plus, dtype=np.float64)
            c_m = np.asarray(corr_minus[..., 0] if np.ndim(corr_minus) == 4 else corr_minus, dtype=np.float64)

    if reuse_corr:
        if run_info.get("minus_affine") is not None:
            c_m = minus_to_plus(c_m, run_info, voxel_sizes)
    else:
        if "field_unscaled" in run_info:
            f_est = np.asarray(run_info["field_unscaled"], dtype=np.float64)
        elif field_scale != 1.0:
            f_est = field / float(field_scale)
        else:
            f_est = field
        f_last = np.moveaxis(f_est, pe, -1)
        c_p = _apply_field_to_data(a, f_last, pe, +1)
        if run_info.get("minus_affine") is not None:
            A_align = np.asarray(run_info["minus_affine"], dtype=np.float64)
            fm = _field_in_moving_frame(f_est, A_align, voxel_sizes)
            fm, _ = _remove_folds(fm, pe)
            c_m_raw = _apply_field_to_data(b, np.moveaxis(fm, pe, -1), pe, -1)
            c_m = minus_to_plus(c_m_raw, run_info, voxel_sizes)
        else:
            c_m = _apply_field_to_data(b, f_last, pe, -1)

    compression = field_compression(field, pe_axis=pe)
    pileup_mask = compression >= float(pileup_threshold)
    mean_c = 0.5 * (c_p + c_m)
    misfit = (
        gaussian_filter(np.abs(c_p - c_m), 1.0)
        / np.maximum(gaussian_filter(mean_c, 3.0), 1e-6)
    ).astype(np.float32)

    field_sd = None
    sig = None
    if n_samples >= 2:
        head = (a > 0.08 * a.max()) | (b > 0.08 * b.max()) if (a.max() > 0 or b.max() > 0) else np.ones_like(a, bool)
        if noise_sigma is None:
            sig = 0.5 * (_noise_sigma_second_diff(a, head) + _noise_sigma_second_diff(b, head))
        else:
            sig = float(noise_sigma)
        rng = np.random.default_rng(seed)
        fields = []
        for _ in range(int(n_samples)):
            ap_n = a + rng.normal(0.0, sig, a.shape)
            bp_n = b + rng.normal(0.0, sig, b.shape)
            _, _, f_k, _ = sucor(ap_n, bp_n, **{**sucor_kw, "verbose": False})
            fields.append(np.asarray(f_k, dtype=np.float32))
        field_sd = np.std(np.stack(fields, axis=0), axis=0, ddof=1).astype(np.float32)

    return {
        "compression": compression,
        "pileup_mask": pileup_mask,
        "misfit": misfit,
        "field_sd": field_sd,
        "noise_sigma": sig,
        "pileup_threshold": float(pileup_threshold),
    }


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


def _resolve_gradient_file(nifti_path, explicit_path, extensions):
    """Return ``explicit_path`` if given, else probe sibling gradient files next to ``nifti_path``."""
    if explicit_path:
        return explicit_path
    base = os.path.abspath(str(nifti_path))
    for ext in (".nii.gz", ".nii"):
        if base.endswith(ext):
            base = base[: -len(ext)]
            break
    else:
        base = os.path.splitext(base)[0]
    for ext in extensions:
        candidate = base + ext
        if os.path.isfile(candidate):
            return candidate
    return None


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


def _header_pe_axis(nifti_path):
    """PE axis from the header of ``nifti_path`` (the phase dimension of the NIfTI dim_info
    field), or None if it is not set or the file cannot be read."""
    if nifti_path is None:
        return None
    import nibabel as nib
    try:
        return nib.load(nifti_path).header.get_dim_info()[1]
    except Exception:
        return None


def _cli_pe_axis(pe_axis, bold_pe, plus, minus, bold=None):
    """The PE axis of a command-line run and, with ``bold``, which of the pair has the BOLD
    series' PE direction. Each is its option if given, else read from PhaseEncodingDirection
    in the BIDS JSON sidecars ("i", "j", "k" are the array axes 0, 1, 2; a trailing "-" is the
    opposite direction). Without a sidecar the axis is read from the NIfTI headers of the pair
    (the phase dimension of dim_info); if they do not give it either, ValueError is raised.
    Without a sidecar the BOLD direction is that of ``plus``.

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
        if known:
            axis, axis_from = "ijk".index(known[0]), "sidecar"
        else:
            in_headers = {a for a in map(_header_pe_axis, (plus, minus)) if a is not None}
            if len(in_headers) > 1:
                raise ValueError("the NIfTI headers of --plus and --minus give different PE "
                                 "axes. Give --pe-axis to set the axis yourself.")
            if not in_headers:
                raise ValueError("the PE axis is in neither the JSON sidecars nor the NIfTI "
                                 "headers of --plus and --minus. Give --pe-axis.")
            axis, axis_from = int(in_headers.pop()), "NIfTI header"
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
        description="SUCOR distortion correction for opposite-PE EPI pairs."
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
                         "--minus (i, j, k are 0, 1, 2), else from the phase dimension in "
                         "their NIfTI headers. Required if neither gives it.")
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
    ap.add_argument("--device", default="cpu", choices=["cpu", "webgpu", "auto"],
                    help="Where the refinement (Stage 4) runs: cpu (default), webgpu (a GPU "
                         "through the wgpu package), or auto (the GPU if one is found).")
    ap.add_argument("--n-cpus", type=int, default=None, metavar="N",
                    help="CPUs to use for SUCOR's parallel steps (eddy/motion "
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
                         "(sucor_eddy.py). Every volume is "
                         "registered to a Gaussian-process q-space prediction of "
                         "itself (rigid motion + low-order eddy field). The field is "
                         "then estimated from each arm's mean b0, and the PE- series "
                         "is moved onto the PE+ grid by the Stage 0 motion first.")
    ap.add_argument("--eddy-iters", type=int, default=2,
                    help="--eddy: outer iterations of the correction (default 2).")
    ap.add_argument("--bvals-plus",
                    help="bvals for --plus (with --eddy: auto-discovered next to --plus if omitted)")
    ap.add_argument("--bvecs-plus",
                    help="bvecs for --plus (with --eddy: auto-discovered next to --plus if omitted)")
    ap.add_argument("--bvals-minus",
                    help="bvals for --minus (with --eddy: auto-discovered next to --minus if omitted)")
    ap.add_argument("--bvecs-minus",
                    help="bvecs for --minus (with --eddy: auto-discovered next to --minus if omitted)")
    ap.add_argument("--uncertainty", action="store_true",
                    help="Also write per-voxel observability and field uncertainty maps "
                         "(*_compression.nii.gz, *_pileup_mask.nii.gz, *_misfit.nii.gz, "
                         "*_field_sd.nii.gz) using default parameters (8 noise repeats, "
                         "pile-up threshold 0.85, seed 0).")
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
        explicit_all = all(
            getattr(args, n) is not None
            for n in ("bvals_plus", "bvecs_plus", "bvals_minus", "bvecs_minus")
        )
        args.bvals_plus = _resolve_gradient_file(args.plus, args.bvals_plus, (".bval", ".bvals"))
        args.bvecs_plus = _resolve_gradient_file(args.plus, args.bvecs_plus, (".bvec", ".bvecs"))
        args.bvals_minus = _resolve_gradient_file(args.minus, args.bvals_minus, (".bval", ".bvals"))
        args.bvecs_minus = _resolve_gradient_file(args.minus, args.bvecs_minus, (".bvec", ".bvecs"))
        missing = [n for n in ("bvals_plus", "bvecs_plus", "bvals_minus", "bvecs_minus")
                   if getattr(args, n) is None]
        if missing:
            ap.error("--eddy could not find --"
                     + ", --".join(m.replace("_", "-") for m in missing)
                     + "; place matching .bval/.bvec files next to --plus/--minus or pass them explicitly")
        if not explicit_all:
            print(f"Eddy gradient files: plus=({args.bvals_plus}, {args.bvecs_plus}), "
                  f"minus=({args.bvals_minus}, {args.bvecs_minus})")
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

    def _check_same_grid(img, other, *, tol_mm=0.1):
        for im in (img, other):
            unit = im.header.get_xyzt_units()[0]
            if unit not in ("mm", "unknown"):
                raise ValueError(f"{im.get_filename()} declares {unit}; give mm.")
        shape = img.shape[:3]
        if other.shape[:3] != shape:
            raise ValueError(
                f"{other.get_filename()} has grid {other.shape[:3]}, "
                f"{img.get_filename()} has {shape}."
            )
        corners = np.array(np.meshgrid(*[(0, n - 1) for n in shape])).reshape(3, -1).T
        gap = np.linalg.norm(
            nib.affines.apply_affine(img.affine - other.affine, corners), axis=1
        ).max()
        if gap > tol_mm:
            raise ValueError(
                f"{other.get_filename()} and {img.get_filename()} differ in position "
                f"by up to {gap:.2f} mm; resample them to one grid first."
            )

    def load_full(p):
        img = nib.load(p)
        return np.asanyarray(img.dataobj), img.affine, img

    def load_3d(p):
        img = nib.load(p)
        d = img.dataobj[..., 0] if img.ndim == 4 else img.dataobj
        return np.asarray(d, dtype=np.float64), img.affine, img

    def save(name, data, affine, *, header=None, dtype=None):
        if header is not None:
            hdr = header.copy()
            if dtype is not None:
                hdr.set_data_dtype(dtype)
                arr = np.asarray(data, dtype=dtype)
            else:
                arr = np.asarray(data)
            img_out = nib.Nifti1Image(arr, affine, hdr)
        else:
            arr = np.asarray(data, dtype=dtype or np.float32)
            img_out = nib.Nifti1Image(arr, affine)
        img_out.to_filename(os.path.join(args.out_dir, name))

    try:
        stems = _output_stems(args.plus, args.minus, args.bold if args.mode == "fmri" else None,
                              args.prefix)
    except ValueError as e:
        ap.error(str(e))
    os.makedirs(args.out_dir, exist_ok=True)

    # dmri: every volume of both inputs is corrected; the field comes from their first volumes.
    # fmri: only the first volume of each fieldmap is needed.
    load_pair = load_full if args.mode == "dmri" else load_3d
    plus, plus_aff, plus_img = load_pair(args.plus)
    minus, minus_aff, minus_img = load_pair(args.minus)
    try:
        _check_same_grid(plus_img, minus_img)
    except ValueError as e:
        ap.error(str(e))
    vox = list(np.sqrt((plus_aff[:3, :3] ** 2).sum(axis=0)))

    # fmri mode: the field of the fieldmap pair is applied to the BOLD series
    bold = bold_aff = bold_img = None
    if args.mode == "fmri":
        bold, bold_aff, bold_img = load_full(args.bold)
        try:
            _check_same_grid(plus_img, bold_img)
        except ValueError as e:
            ap.error(str(e))

    eddy = args.eddy and args.mode == "dmri"
    if eddy:
        import sucor_eddy
        plus_full, minus_full = plus, minus
        bvals_plus, bvecs_plus = np.loadtxt(args.bvals_plus), np.loadtxt(args.bvecs_plus)
        bvals_minus, bvecs_minus = np.loadtxt(args.bvals_minus), np.loadtxt(args.bvecs_minus)
        # the evaluated method estimates the field from each image's mean b0
        plus, minus = sucor_eddy.mean_b0_pair(plus_full, minus_full, bvals_plus, bvals_minus)

    info = {}
    common_kw = dict(
        pe_axis=args.pe_axis,
        tau_charb=args.tau_charb,
        refine=not args.no_refine,
        align_arms=not args.no_align_arms,
        denoise_every=args.denoise_every,
        harmonize_gain=not args.no_gain,
        voxel_sizes=vox,
        device=args.device,
        field_scale=field_scale,
    )

    def _save_uncertainty(field_plus, c_p_arg, c_m_arg, *, applied_field=None):
        if not args.uncertainty:
            return
        unc = estimate_uncertainty(
            plus, minus,
            field=field_plus,
            corr_plus=c_p_arg,
            corr_minus=c_m_arg,
            pe_axis=args.pe_axis,
            voxel_sizes=vox,
            n_samples=8,
            info=info,
            tau_charb=args.tau_charb,
            refine=not args.no_refine,
            align_arms=not args.no_align_arms,
            harmonize_gain=not args.no_gain,
            denoise_every=args.denoise_every,
            field_scale=field_scale,
            device=args.device,
        )
        if applied_field is not None:
            unc["compression"] = field_compression(applied_field, pe_axis=args.pe_axis)
            unc["pileup_mask"] = unc["compression"] >= unc["pileup_threshold"]
        save(f"{stems['pair']}_compression.nii.gz", unc["compression"], plus_aff)
        save(f"{stems['pair']}_pileup_mask.nii.gz", unc["pileup_mask"], plus_aff, dtype=np.uint8)
        save(f"{stems['pair']}_misfit.nii.gz", unc["misfit"], plus_aff)
        if unc["field_sd"] is not None:
            save(f"{stems['pair']}_field_sd.nii.gz", unc["field_sd"], plus_aff)

    if args.mode == "fmri":
        c_bold, saved_field, saved_jac = sucor_bold(
            bold, plus, minus,
            bold_pe_direction=args.bold_pe,
            jacobian_modulation=args.bold_jacobian,
            info_out=info,
            **common_kw,
        )
        save(f"{stems['bold']}_corrected.nii.gz", c_bold, bold_aff, header=bold_img.header)
        save(f"{stems['pair']}_field.nii.gz", saved_field, plus_aff)
        save(f"{stems['pair']}_jacobian.nii.gz", saved_jac, plus_aff)
        _save_uncertainty(info["field_plus"], None, None, applied_field=saved_field)
        print(f"Saved to {args.out_dir}/")
        return

    c_plus, c_minus, field, jacobian = sucor(
        plus, minus,
        info_out=info,
        **common_kw,
    )

    if eddy:
        plus_ec, minus_ec, bvecs_lr_rot, bvecs_minus_rot = sucor_eddy.eddy_correct_pair(
            plus_full, minus_full, bvals_plus, bvecs_plus, bvals_minus, bvecs_minus, field,
            args.pe_axis, vox, plus_aff, minus_affine=info.get("minus_affine"),
            n_iter=args.eddy_iters)
        save(f"{stems['plus']}_corrected.nii.gz", plus_ec, plus_aff, header=plus_img.header)
        hdr_minus = minus_img.header.copy()
        hdr_minus.set_qform(*plus_img.header.get_qform(coded=True))
        hdr_minus.set_sform(*plus_img.header.get_sform(coded=True))
        save(f"{stems['minus']}_corrected.nii.gz", minus_ec, plus_aff, header=hdr_minus)
        np.savetxt(os.path.join(args.out_dir, f"{stems['plus']}_corrected.bvec"), bvecs_lr_rot)
        np.savetxt(os.path.join(args.out_dir, f"{stems['minus']}_corrected.bvec"), bvecs_minus_rot)
        for src_bval, stem in ((args.bvals_plus, stems["plus"]), (args.bvals_minus, stems["minus"])):
            dst_bval = os.path.join(args.out_dir, f"{stem}_corrected.bval")
            if os.path.abspath(src_bval) != os.path.abspath(dst_bval):
                shutil.copyfile(src_bval, dst_bval)
    else:
        # the corrected PE- image stays on the grid of its own acquisition (see sucor())
        save(f"{stems['plus']}_corrected.nii.gz", c_plus, plus_aff, header=plus_img.header)
        save(f"{stems['minus']}_corrected.nii.gz", c_minus, minus_aff, header=minus_img.header)
    save(f"{stems['pair']}_field.nii.gz", field, plus_aff)
    save(f"{stems['pair']}_jacobian.nii.gz", jacobian, plus_aff)
    _save_uncertainty(field, c_plus, c_minus)
    print(f"Saved to {args.out_dir}/")


if __name__ == "__main__":
    main()
