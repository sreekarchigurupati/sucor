import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sucor_eddy


def test_decompose_affine_rigid_recovers_rotation():
    # Build a known rigid affine (small rotation about z + translation), voxel space.
    theta = 0.05
    c, s = np.cos(theta), np.sin(theta)
    R = np.eye(4)
    R[0, 0], R[0, 1] = c, -s
    R[1, 0], R[1, 1] = s, c
    R[:3, 3] = [1.5, -0.7, 0.3]
    rigid, eddy_lin = sucor_eddy._decompose_affine(R, pe_axis=0)
    # Pure rigid input -> rigid part ~= input, eddy linear part ~= 0.
    assert np.allclose(rigid, R, atol=1e-6)
    assert abs(eddy_lin) < 1e-6


def test_decompose_affine_extracts_pe_scale():
    # Affine with a pure PE-axis scale (eddy-like) -> nonzero eddy_lin, rigid ~ identity rotation.
    A = np.eye(4)
    A[0, 0] = 1.08  # 8% scale along PE axis 0
    rigid, eddy_lin = sucor_eddy._decompose_affine(A, pe_axis=0)
    assert eddy_lin > 0.0
    # rigid rotation should be ~identity (no rotation in a pure scale)
    assert np.allclose(rigid[:3, :3] @ rigid[:3, :3].T, np.eye(3), atol=1e-3)


from scipy.ndimage import map_coordinates


def _make_blob(shape, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(shape)
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(v, 3.0).astype(np.float64) + 5.0


def test_joint_warp_identity():
    # Identity affine + zero field -> output equals input (interior).
    vol = _make_blob((20, 22, 18))
    field = np.zeros_like(vol)
    out = sucor_eddy._joint_resample(vol, field, np.gradient(field, axis=0), np.eye(4), 0)
    interior = (slice(2, -2),) * 3
    assert np.allclose(out[interior], vol[interior], atol=1e-6)


def test_joint_warp_recovers_known_pe_shift():
    # Forward-distort a volume by a constant PE shift, then correct it back
    # using the same field with identity affine; interior should match.
    vol = _make_blob((24, 24, 20), seed=1)
    shift = 1.7  # voxels along PE axis 0
    field = np.full_like(vol, shift)  # corrected->raw forward displacement
    # Build the distorted "raw" under that convention: a corrected voxel y is
    # sampled from raw at y + field, so the forward distortion is the inverse,
    # raw(x) = vol(x - field). This matches SUCOR's pullback (corrected = raw at
    # edges + u for PE+), so _joint_resample(raw, field, ...) recovers vol.
    coords = np.indices(vol.shape, dtype=np.float64)
    coords[0] -= shift
    raw = map_coordinates(vol, coords, order=1, mode="nearest")
    out = sucor_eddy._joint_resample(raw, field, np.gradient(field, axis=0), np.eye(4), 0)
    interior = (slice(3, -3),) * 3
    # constant shift -> jacobian ~ 1; recovered volume ~ original
    assert np.corrcoef(out[interior].ravel(), vol[interior].ravel())[0, 1] > 0.99


def test_quadratic_eddy_recovers_independent_nonlinear_pe_warp():
    """Forward-warp a continuous density, then recover its quadratic PE field."""
    from scipy.ndimage import gaussian_filter
    from sucor_eddy import estimate_volume_eddy_field

    shape = (24, 25, 20)
    rng = np.random.default_rng(19)
    clean = gaussian_filter(rng.uniform(0.5, 1.5, shape), 1.1) + 0.3
    x, y, z = np.indices(shape, dtype=float)
    xn = (x - shape[0] / 2) / (shape[0] / 2)
    yn = (y - shape[1] / 2) / (shape[1] / 2)
    zn = (z - shape[2] / 2) / (shape[2] / 2)
    field = 0.15 + 0.8 * xn * yn + 0.65 * zn * zn - 0.5 * yn * yn
    # Invert raw coordinate = corrected coordinate + field(corrected).
    raw_y = y.copy()
    for _ in range(12):
        raw_y = y - (0.15 + 0.8 * xn * ((raw_y - shape[1] / 2) / (shape[1] / 2))
                     + 0.65 * zn * zn
                     - 0.5 * ((raw_y - shape[1] / 2) / (shape[1] / 2)) ** 2)
    derivative = (0.8 * xn - (raw_y - shape[1] / 2) / (shape[1] / 2)) / (shape[1] / 2)
    raw = map_coordinates(clean, [x, raw_y, z], order=1, mode="nearest")
    raw /= 1 + derivative

    linear_corr, linear_field = estimate_volume_eddy_field(raw, clean, 1, field_model="linear")
    quad_corr, quad_field = estimate_volume_eddy_field(raw, clean, 1, field_model="quadratic")
    interior = (slice(3, -3), slice(3, -3), slice(4, -4))
    field_interior = (slice(3, -3), slice(4, -4), slice(3, -3))
    expected = np.moveaxis(field[field_interior], 1, -1)
    linear_error = np.mean((linear_field[interior] - expected) ** 2)
    quad_error = np.mean((quad_field[interior] - expected) ** 2)
    assert quad_error < 0.6 * linear_error
    assert np.mean((quad_corr[field_interior] - clean[field_interior]) ** 2) < (
        np.mean((linear_corr[field_interior] - clean[field_interior]) ** 2))

def test_sucor_eddy_fork_pool_matches_serial_bit_for_bit():
    # The fork pool (arrays inherited via _POOL, susceptibility-only resample computed
    # once and cached) must reproduce the serial path exactly, rigid motion included.
    # Runs in a fresh interpreter: on macOS, forking after dipy/torch have started
    # threads in the parent (earlier tests, or the serial path) segfaults the workers --
    # pre-existing, also in the pre-optimisation code; Linux is unaffected.
    import subprocess
    code = r"""
import sys, numpy as np
sys.path.insert(0, %r)
from scipy.ndimage import gaussian_filter
import sucor_eddy
rng = np.random.default_rng(3)
base = gaussian_filter(np.random.default_rng(4).standard_normal((24, 24, 16)), 3.0) + 5.0
n = 10
bvals = np.array([0.0, 0.0] + [1000.0] * (n - 2))
dirs = rng.standard_normal((3, n)); dirs /= np.linalg.norm(dirs, axis=0); dirs[:, :2] = 0.0
series = np.stack([base * (1.0 - 0.3 * (b > 0)) + rng.normal(0, 0.05, base.shape)
                   for b in bvals], axis=-1)
field = 0.8 * np.exp(-((np.indices(base.shape)[0] - 12.0) / 6.0) ** 2)
kw = dict(affine=np.diag([1.25, 1.25, 1.25, 1.0]), n_iter=2, correct_motion=True, verbose=False)
# every pooled run before any serial one (fork after threads start crashes on macOS)
c2, b2, i2 = sucor_eddy.eddy_correct_series(series, bvals, dirs, field, 0, [1.25] * 3,
                                            n_workers=3, **kw)
kw_nr = dict(kw, correct_motion=False)                        # no cached sc0 in the fork pool
d2, _, _ = sucor_eddy.eddy_correct_series(series, bvals, dirs, field, 0, [1.25] * 3,
                                          n_workers=3, **kw_nr)
q2, _, iq2 = sucor_eddy.eddy_correct_series(series, bvals, dirs, field, 0, [1.25] * 3,
                                             n_workers=3, field_model="quadratic", **kw_nr)
c1, b1, i1 = sucor_eddy.eddy_correct_series(series, bvals, dirs, field, 0, [1.25] * 3,
                                            n_workers=1, **kw)
d1, _, _ = sucor_eddy.eddy_correct_series(series, bvals, dirs, field, 0, [1.25] * 3,
                                          n_workers=1, **kw_nr)
q1, _, iq1 = sucor_eddy.eddy_correct_series(series, bvals, dirs, field, 0, [1.25] * 3,
                                             n_workers=1, field_model="quadratic", **kw_nr)
ok = (np.array_equal(c1, c2) and np.array_equal(b1, b2)
      and i1["iter_updates"] == i2["iter_updates"] and np.array_equal(d1, d2)
      and np.array_equal(q1, q2) and iq1["iter_updates"] == iq2["iter_updates"]
      and i1["field_model"] == "linear" and iq1["field_model"] == "quadratic")
print("IDENTICAL" if ok else "DIFFERENT")
""" % os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip().endswith("IDENTICAL"), r.stdout


def test_pool_after_serial_run_in_same_process():
    # A serial run uses Accelerate's multithreaded BLAS in the parent (on macOS, through
    # Grand Central Dispatch); forked workers then segfaulted in their first BLAS call of
    # the same kind. Serial-then-pool in one process must work and agree bit for bit.
    import subprocess
    code = r"""
import sys, numpy as np
sys.path.insert(0, %r)
from scipy.ndimage import gaussian_filter, map_coordinates
import sucor, sucor_eddy
rng = np.random.default_rng(3)
base = gaussian_filter(np.random.default_rng(4).standard_normal((24, 24, 16)), 3.0) + 5.0
bvals = np.array([0.0, 0.0] + [1000.0] * 8)
dirs = rng.standard_normal((3, 10)); dirs /= np.linalg.norm(dirs, axis=0); dirs[:, :2] = 0.0
series = np.stack([base * (1.0 - 0.3 * (b > 0)) + rng.normal(0, 0.05, base.shape)
                   for b in bvals], axis=-1)
c = np.indices(base.shape, dtype=np.float64); c[0] += 0.8
series[..., 4] = map_coordinates(series[..., 4], c, order=1, mode="nearest")
field = 0.8 * np.exp(-((np.indices(base.shape)[0] - 12.0) / 6.0) ** 2)
aff = np.diag([1.25, 1.25, 1.25, 1.0])
kw = dict(affine=aff, n_iter=2, correct_motion=True, verbose=False)
s1 = sucor_eddy.eddy_correct_series(series, bvals, dirs, field, 0, [1.25] * 3, n_workers=1, **kw)
s3 = sucor_eddy.eddy_correct_series(series, bvals, dirs, field, 0, [1.25] * 3, n_workers=3, **kw)
ok = np.array_equal(s1[0], s3[0]) and np.array_equal(s1[1], s3[1])
print("IDENTICAL" if ok else "DIFFERENT")
""" % os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip().endswith("IDENTICAL"), r.stdout


def test_spawn_pool_matches_serial():
    # Fallback where forked workers are unsafe (macOS without BLASSetThreading): the
    # spawn pool passes arrays in the job tuples and must reproduce the serial result.
    import subprocess
    code = r"""
import sys, multiprocessing as mp, numpy as np
sys.path.insert(0, %r)
from scipy.ndimage import gaussian_filter
import sucor, sucor_eddy
sucor_eddy.worker_process_context = lambda: mp.get_context("spawn")
rng = np.random.default_rng(3)
base = gaussian_filter(np.random.default_rng(4).standard_normal((24, 24, 16)), 3.0) + 5.0
bvals = np.array([0.0, 0.0] + [1000.0] * 8)
dirs = rng.standard_normal((3, 10)); dirs /= np.linalg.norm(dirs, axis=0); dirs[:, :2] = 0.0
series = np.stack([base * (1.0 - 0.3 * (b > 0)) + rng.normal(0, 0.05, base.shape)
                   for b in bvals], axis=-1)
field = 0.8 * np.exp(-((np.indices(base.shape)[0] - 12.0) / 6.0) ** 2)
kw = dict(affine=np.diag([1.25, 1.25, 1.25, 1.0]), n_iter=2, correct_motion=True, verbose=False)
if __name__ == "__main__":
    a = sucor_eddy.eddy_correct_series(series, bvals, dirs, field, 0, [1.25] * 3, n_workers=3, **kw)
    b = sucor_eddy.eddy_correct_series(series, bvals, dirs, field, 0, [1.25] * 3, n_workers=1, **kw)
    ok = np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    print("IDENTICAL" if ok else "DIFFERENT")
""" % os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)                                  # spawn needs an importable __main__
    try:
        r = subprocess.run([sys.executable, f.name], capture_output=True, text=True, timeout=600)
    finally:
        os.unlink(f.name)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip().endswith("IDENTICAL"), r.stdout


def test_qspace_kernel_positive_semidefinite():
    rng = np.random.default_rng(7)
    bvals = np.array([0.0, 0.0, 0.0] + [1000.0] * 30 + [2000.0] * 30)
    bvecs = rng.standard_normal((3, len(bvals)))
    bvecs /= np.linalg.norm(bvecs, axis=0)
    bvecs[:, :3] = 0.0
    theta, is_dir = sucor_eddy._angular_gram(bvecs)
    for l_ang in (0.1, 0.3, 0.5, 1.0, 1.5, 2.0, 5.0):
        for mix in (0.0, 0.5, 1.0):
            K = sucor_eddy._qspace_kernel(theta, bvals, is_dir, l_ang, 1000.0, mix)
            assert np.linalg.eigvalsh(K).min() > -1e-12
