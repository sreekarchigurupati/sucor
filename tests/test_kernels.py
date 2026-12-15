"""The building blocks of SUCOR: pullbacks, the compiled kernels of Stages 0 and 4, the fold
removal, Stage 2 on a known shift, and the choice of device."""

import numpy as np
from numpy.testing import (
    assert_allclose,
    assert_array_equal,
    assert_equal,
    assert_raises,
)
import pytest
from scipy.ndimage import shift as ndshift

import sucor as sc
from sucor_kernels import upsample_trilinear
import sucor_webgpu

VOX = [2.0, 2.0, 2.0]
PE = 0


@pytest.fixture(autouse=True)
def _sucor_threads():
    """Tests that call the stages directly need the thread setup ``sucor``
    does."""
    with sc._threads(2):
        yield


def _phantom(*, shape=(40, 46, 34), seed=0):
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    c = [s // 2 for s in shape]
    r = np.sqrt(
        ((zz - c[0]) / 13.0) ** 2
        + ((yy - c[1]) / 15.0) ** 2
        + ((xx - c[2]) / 10.0) ** 2
    )
    v = np.zeros(shape, np.float64)
    v[r < 1.0] = 100.0
    v[r < 0.6] = 170.0
    # asymmetric internal structure, so that rigid motion is identifiable
    v[c[0] // 2 : c[0], c[1] : c[1] + 7, :] += 55.0
    v[:, :, c[2] : c[2] + 5] += 25.0 * (r[:, :, c[2] : c[2] + 5] < 1.0)
    return v + rng.normal(0, 0.8, shape)


def _smooth_field(shape, *, peak=3.0):
    """A smooth, sinus-like PE displacement concentrated inferiorly."""
    zz, yy, xx = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    c = [s / 2 for s in shape]
    g = np.exp(
        -(
            ((zz - c[0] * 0.6) / 7.0) ** 2
            + ((yy - c[1] * 0.7) / 9.0) ** 2
            + ((xx - c[2]) / 12.0) ** 2
        )
    )
    return peak * g


def _make_pair(*, motion_mm=(0.0, 0.0, 0.0)):
    """An opposite-PE pair that SUCOR's own pullback inverts: the inverse of
    the pullback by +u is the pullback by -u, so the distorted PE+ arm is
    built with the PE- correction and vice versa."""
    gt = _phantom()
    field = _smooth_field(gt.shape)
    plus = sc.apply_field(gt, field, pe_axis=PE, pe_direction="minus")
    minus = sc.apply_field(gt, field, pe_axis=PE, pe_direction="plus")
    if any(motion_mm):
        minus = ndshift(minus, np.array(motion_mm) / np.array(VOX), order=1)
    return plus, minus, field, gt


def _self_nrmse(a, b):
    m = (a > 0.08 * a.max()) | (b > 0.08 * b.max())
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2)) / np.mean(np.abs(a[m])))


def _sucor(plus, minus, **kw):
    kw.setdefault("pe_axis", PE)
    kw.setdefault("verbose", False)
    return sc.sucor(plus, minus, voxel_sizes=VOX, **kw)


# ---------------------------------------------------------------------------
# Transport and pullback
# ---------------------------------------------------------------------------


def test_pullback_conserves_mass_and_is_identity_at_zero():
    rng = np.random.default_rng(1)
    rho = rng.uniform(0, 5, (50, 30))
    edges = np.arange(31, dtype=np.float64) - 0.5
    assert_allclose(
        sc._pullback_batch(rho, np.tile(edges, (50, 1))), rho, rtol=1e-12, atol=1e-12
    )
    # a smooth, fold-free displacement; the end edges stay put
    u = rng.uniform(-2, 2, (50, 1)) * np.sin(np.pi * np.arange(31) / 30)[None]
    out = sc._pullback_batch(rho, edges[None, :] + u)
    assert_allclose(out.sum(1), rho.sum(1), rtol=1e-12)


def test_pullback_ties_land_on_the_grid():
    """Edges that sit exactly on the grid (zero displacement, everywhere in the
    background) must be found on the side the NumPy pullback uses, so that a
    zero field leaves both images as they are; a closed-form floor(x + 0.5)
    lands on the other side in float32."""
    rng = np.random.default_rng(2)
    for dtype, tol in ((np.float32, 1e-4), (np.float64, 1e-12)):
        a = rng.uniform(0, 5, (4, 5, 16)).astype(dtype)
        b = rng.uniform(0, 5, (4, 5, 16)).astype(dtype)
        fs = sc._FluidSSD(a, b_pe=b)
        val, _ = fs.value_grad(np.zeros_like(a))
        direct = ((a.astype(np.float64) - b) ** 2).sum() / fs.den
        assert_allclose(val, direct, rtol=tol)


def test_cubic_pullback_conserves_mass_and_is_nonnegative():
    rng = np.random.default_rng(3)
    rho = rng.uniform(0, 5, (50, 30))
    rho[:, 10:13] = 0.0
    edges = np.arange(31, dtype=np.float64) - 0.5
    u = rng.uniform(-2, 2, (50, 1)) * np.sin(np.pi * np.arange(31) / 30)[None]
    out = sc._pullback_batch_cubic(rho, edges[None, :] + u)
    assert_allclose(out.sum(1), rho.sum(1), rtol=1e-12)
    assert out.min() >= 0.0
    assert_allclose(
        sc._pullback_batch_cubic(rho, np.tile(edges, (50, 1))), rho, atol=1e-12
    )


def _numeric_grad(f, x, *, eps=1e-6):
    """Central differences of the scalar ``f`` in every entry of ``x``."""
    g = np.empty(x.shape)
    for i in np.ndindex(x.shape):
        up, down = x.copy(), x.copy()
        up[i] += eps
        down[i] -= eps
        g[i] = (f(up) - f(down)) / (2 * eps)
    return g


def test_ssd_gradient_matches_finite_differences():
    rng = np.random.default_rng(4)
    for shape in ((3, 4, 9), (2, 3, 2)):
        a = rng.uniform(0, 5, shape)
        b = rng.uniform(0, 5, shape)
        u = rng.uniform(-0.4, 0.4, shape)
        u[0, 0] *= 20  # edges of this line leave the field of view
        fs = sc._FluidSSD(a, b_pe=b)
        _, grad = fs.value_grad(u)
        ref = _numeric_grad(lambda v, fs=fs: fs.value_grad(v)[0], u)
        assert_allclose(grad, ref, rtol=1e-5, atol=1e-9)


@pytest.mark.parametrize("pe", [0, 1, 2])
def test_joint_motion_gradient_matches_finite_differences(pe):
    """The gradient of the SSD in the field and in the rigid motion of the
    PE- image, and its independence of the thread count."""
    rng = np.random.default_rng(6)
    shape = (7, 6, 5)
    a = rng.uniform(0, 5, shape)
    vol = rng.uniform(0, 5, shape)
    spacing = np.array([2.0, 1.5, 1.0])
    origin = np.array([0.4, 0.0, -0.3])
    center = [8.0, 5.0, 3.0]
    u = np.ascontiguousarray(np.moveaxis(rng.uniform(-0.4, 0.4, shape), pe, -1))
    rot_v = np.array([0.02, -0.03, 0.01])
    trans = np.array([0.3, -0.2])
    fs = sc._FluidSSD(np.moveaxis(a, pe, -1))

    def value(uu, rv, tr):
        A = sc._pe_pair_rigid_transform(rv, tr, center, pe)
        return fs.value_grad_motion(
            uu, pe, vol, A[:3, :3], A[:3, 3], spacing, spacing, origin
        )

    val, gu, g_rot, g_shift = value(u, rot_v, trans)
    g_rv, g_tr = sc._pe_pair_rigid_grads(rot_v, center, pe, g_rot, g_shift)
    assert_allclose(
        gu, _numeric_grad(lambda v: value(v, rot_v, trans)[0], u), rtol=1e-5, atol=1e-9
    )
    assert_allclose(
        g_rv, _numeric_grad(lambda v: value(u, v, trans)[0], rot_v), rtol=1e-5
    )
    assert_allclose(
        g_tr, _numeric_grad(lambda v: value(u, rot_v, v)[0], trans), rtol=1e-5
    )
    for nt in (1, 5):
        with sc._threads(nt):
            other = value(u, rot_v, trans)
        assert_equal(other[0], val)
        for x, y in zip(other[1:], (gu, g_rot, g_shift)):
            assert_array_equal(x, y)


def test_rotation_derivative():
    for w in (np.array([0.3, -0.2, 0.5]), np.array([2e-5, -1e-5, 3e-5]), np.zeros(3)):
        R, dR = sc._rotation(w)
        assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
        for k in range(3):
            e = np.zeros(3)
            e[k] = 1e-6
            ref = (sc._rotation(w + e)[0] - sc._rotation(w - e)[0]) / 2e-6
            assert_allclose(dR[k], ref, atol=1e-8)


def test_upsampling_undoes_the_block_average_of_a_linear_ramp():
    # even and odd lengths, which the block average pads
    for shape, ss in (((12, 8, 16), 2), ((13, 9, 15), 2), ((16, 12, 20), 4)):
        z, y, x = np.indices(shape, dtype=np.float32)
        f = 2 * z - y + 0.5 * x
        out = sc._upsample(sc._block_sub(f, ss), shape, ss)
        inside = tuple(slice(ss, (n // ss - 1) * ss) for n in shape)
        assert_allclose(out[inside], f[inside], atol=1e-4)
    f = np.random.default_rng(0).random((5, 4, 6)).astype(np.float32)
    same = np.empty_like(f)
    upsample_trilinear(f, same, 0, 1)
    assert_array_equal(same, f)


def test_rigid_size_does_not_depend_on_the_origin():
    center = np.array([120.0, 90.0, 80.0])
    A = sc._pe_pair_rigid_transform(np.array([0.0, 0.0, 0.002]), np.zeros(2), center, 0)
    mm, deg = sc._rigid_size(A, center)
    assert mm < 1e-9
    assert_allclose(deg, np.degrees(0.002), rtol=1e-6)
    A = sc._pe_pair_rigid_transform(np.zeros(3), np.array([3.0, -4.0]), center, 0)
    assert_allclose(sc._rigid_size(A, center), (5.0, 0.0), atol=1e-6)


def test_fold_projection_bounds_the_pe_gradient():
    rng = np.random.default_rng(5)
    u = np.cumsum(rng.normal(0, 0.8, (5, 6, 40)), axis=-1).astype(np.float32)
    u[0] = 0.01 * rng.normal(size=(6, 40))  # lines within the bound
    bound = 1.0 - sc.FOLD_EPS
    assert np.abs(np.diff(u[1:], axis=-1)).max() > 1.0
    p, n_lines = sc._remove_folds(u, -1)
    assert n_lines == 24
    assert np.abs(np.diff(p.astype(np.float64), axis=-1)).max() < 1.0
    assert_array_equal(p[0], u[0])
    assert_allclose(p.mean(-1), u.mean(-1), atol=1e-5)
    jac = sc.field_jacobian(p, pe_axis=2)
    assert jac.min() > 0.0 and jac.max() < 2.0
    # the projection is the closest field within the bound: projecting again
    # changes nothing
    p2, n2 = sc._remove_folds(p, -1)
    assert n2 == 0 and p2 is p
    assert bound < 1.0


def test_column_ot_recovers_a_uniform_shift():
    """Columns holding a profile and its copy shifted by 2 voxels: the
    half-displacement is 1 voxel wherever the profile has mass. The weakest
    column falls below the mass floor and gets no displacement."""
    n = 60
    x = np.arange(n, dtype=np.float64)
    prof = np.exp(-(((x - 30) / 6.0) ** 2))
    scale = np.arange(1.0, 11.0)[:, None]
    a = scale * np.interp(x - 1.0, x, prof)
    b = scale * np.interp(x + 1.0, x, prof)
    f, conf, valid = sc.compute_column_ot(a, b)
    assert not valid[0] and valid[1:].all()
    assert_array_equal(f[0], 0.0)
    assert_allclose(conf[1:], 1.0, atol=1e-6)
    core = prof > 0.2
    assert_allclose(f[1:, core], 1.0, atol=0.05)



def test_device():
    plus, minus, _, _ = _make_pair()
    assert_raises(ValueError, sc.sucor, plus, minus, voxel_sizes=VOX, device="cuda")
    if sucor_webgpu.unavailable_reason() is not None:
        assert_raises(RuntimeError, sc.sucor, plus, minus, voxel_sizes=VOX, device="webgpu")
        assert_equal(sc.resolve_device("auto"), "cpu")


@pytest.mark.skipif(
    sucor_webgpu.unavailable_reason() is not None, reason="No WebGPU device"
)
def test_webgpu_level_agrees_with_the_cpu():
    """A level of the refinement on the GPU: the CPU's field to rounding,
    which the iteration amplifies."""
    plus, minus, field, _ = _make_pair()
    scale = 100.0 / plus.mean()
    a, b = (plus * scale).astype(np.float32), (minus * scale).astype(np.float32)
    start = np.zeros(a.shape, dtype=np.float32)
    for pe in (0, 2):
        args = (
            np.moveaxis(start, 0, pe),
            np.moveaxis(a, 0, pe),
            np.moveaxis(b, 0, pe),
            pe,
            10,
            1.5,
            1.0,
            0.2,
        )
        kw = {"momentum": 0.95, "patience": 15}
        f_cpu, d_cpu = sc._run_level(*args, device="cpu", **kw)
        f_gpu, d_gpu = sc._run_level(*args, device="webgpu", **kw)
        assert_equal(d_gpu["nit"], d_cpu["nit"])
        assert_allclose(d_gpu["ssd"], d_cpu["ssd"], rtol=1e-4)
        assert np.abs(f_cpu).max() > 1.0
        assert_allclose(f_gpu, f_cpu, atol=1e-3)




# ---------------------------------------------------------------------------
# Stage 3
# ---------------------------------------------------------------------------


def _stage3_inputs(shape=(40, 36, 48), seed=1):
    """A transport field with noise and a hole of lines without an estimate, PE last."""
    rng = np.random.default_rng(seed)
    x, y, z = np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij")
    field0 = 3.0 * np.exp(-(x**2 + y**2) / 0.3) * np.cos(2 * z) + rng.normal(0, 0.4, shape)
    valid = np.ones(shape, dtype=bool)
    valid[:6, :5] = False
    return field0, valid


def test_stage3_smooths_and_does_not_depend_on_the_thread_count():
    field0, valid = _stage3_inputs()
    out = {}
    for nt in (1, 4, 1):
        with sc._threads(nt):
            out.setdefault(nt, []).append(sc.fast_charbonnier(field0, valid, tau=1.5, n_artur=5))
    assert_array_equal(out[1][0], out[1][1])
    assert_array_equal(out[1][0], out[4][0])
    f = out[1][0]
    assert np.isfinite(f).all()
    # smoother than the input across PE, and still close to it where there is data
    assert np.abs(np.diff(f, axis=0)).mean() < 0.7 * np.abs(np.diff(field0, axis=0)).mean()
    assert np.abs(f - field0)[valid].mean() < 0.6
