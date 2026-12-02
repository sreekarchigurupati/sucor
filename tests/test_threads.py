"""SuCor runs its CPU threads on its own pool: output does not depend on the thread
count, and an OpenMP runtime in the process (DIPY's macOS wheel bundles its own libomp) does
not matter.

The checks run in subprocesses, so each starts with only the libraries it loads."""
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PAIR = r"""
import numpy as np
def pair(shape=(48, 40, 12), seed=0):
    rng = np.random.default_rng(seed)
    x, y, z = np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij")
    obj = np.exp(-(x ** 2 / 0.4 + y ** 2 / 0.5 + z ** 2 / 0.8)) * (1 + 0.3 * np.cos(6 * y))
    u = 2.0 * np.exp(-((x - 0.2) ** 2 + y ** 2) / 0.2)
    grid = np.arange(shape[0], dtype=float)
    def warp(sign):
        out = np.empty_like(obj)
        for j in range(shape[1]):
            for k in range(shape[2]):
                pos = grid + sign * u[:, j, k]
                jac = np.gradient(pos)
                out[:, j, k] = np.interp(grid, pos, obj[:, j, k] / np.maximum(jac, 1e-3))
        return out + 0.002 * rng.standard_normal(shape)
    return warp(+1).astype(np.float32), warp(-1).astype(np.float32)
"""


def _py(code, env=None):
    e = dict(os.environ, **(env or {}))
    r = subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {ROOT!r})\n" + code],
                       capture_output=True, text=True, env=e, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


def test_output_independent_of_thread_count():
    out = _py(PAIR + r"""
import sucor, hashlib
a, b = pair()
h = []
for n in (1, 4, 1, 4):
    assert sucor.configure_threads(n) == n
    res = sucor.sucor(a, b, pe_axis=0, voxel_sizes=[2.0] * 3, verbose=False, align_arms=True)
    assert sucor._num_threads() == 1              # the count is only in force inside a call
    h.append(hashlib.sha1(b"".join(np.ascontiguousarray(o).tobytes()
                                   for o in res if isinstance(o, np.ndarray))).hexdigest())
print(len(set(h)))
""")
    assert out.strip().endswith("1"), out


def test_default_threads_follow_cpu_budget():
    out = _py("import sucor; print(sucor.configure_threads())", env={"SUCOR_N_CPUS": "3"})
    assert out.split() == ["3"], out


def test_thread_count_is_in_force_inside_a_call_only():
    out = _py(r"""
import sucor
sucor.configure_threads(3)
seen = []
probe = sucor._with_thread_context(lambda: seen.append(sucor._num_threads()))
probe()
print(seen[0], sucor._num_threads())
""")
    assert out.split() == ["3", "1"], out


def test_threads_run_next_to_another_openmp_runtime():
    """DIPY's OpenMP code first (its wheel's own runtime), then
    SuCor on several threads, then DIPY again: no crash, no hang, no warning, and the
    output of one thread."""
    pytest.importorskip("dipy")
    out = _py(PAIR + r"""
import warnings, hashlib
from dipy.denoise.nlmeans import nlmeans
x = np.random.default_rng(0).normal(100, 5, (24, 24, 24))
nlmeans(x, sigma=5.0, patch_radius=1, block_radius=2, rician=False, num_threads=4)
import sucor
a, b = pair()
h = []
with warnings.catch_warnings():
    warnings.simplefilter("error")
    for n in (4, 1):
        sucor.configure_threads(n)
        res = sucor.sucor(a, b, pe_axis=0, voxel_sizes=[2.0] * 3, verbose=False)
        h.append(hashlib.sha1(b"".join(np.ascontiguousarray(o).tobytes() for o in res)).hexdigest())
        nlmeans(x, sigma=5.0, patch_radius=1, block_radius=2, rician=False, num_threads=4)
print(len(set(h)))
""")
    assert out.strip().endswith("1"), out


def test_stages_run_with_single_threaded_blas(monkeypatch):
    """Stages 3 and 4 run with BLAS on one thread (a multithreaded BLAS pool spinning beside
    SuCor's threads slows them down), and the limit is lifted after."""
    threadpoolctl = pytest.importorskip("threadpoolctl")
    import sucor as S

    def blas_threads():
        return [d["num_threads"] for d in threadpoolctl.threadpool_info() if d["user_api"] == "blas"]

    np.dot(np.ones(4), np.ones(4))                     # make sure numpy's BLAS is loaded
    before = blas_threads()
    if not before:
        pytest.skip("no BLAS library visible to threadpoolctl")
    seen = []
    probe = S._blas_single_thread(lambda: seen.append(blas_threads()))
    probe()
    assert seen and all(n == 1 for n in seen[0])
    assert blas_threads() == before
    for fn in (S.fluid_refine, S.fast_charbonnier):
        assert getattr(fn, "__wrapped__", None) is not None
