"""Tests of the eddy-current and motion correction that goes with SUCOR."""

import numpy as np
from numpy.testing import assert_allclose, assert_equal
from scipy.ndimage import gaussian_filter, map_coordinates

import sucor as sc
import sucor_eddy
from sucor_kernels import (
    gradient_normal_equations,
    rigid_eddy_normal_equations,
)


def _blob(shape, *, seed=0):
    rng = np.random.default_rng(seed)
    return gaussian_filter(rng.standard_normal(shape), 3.0) + 5.0


def test_decompose_affine():
    theta = 0.05
    c, s = np.cos(theta), np.sin(theta)
    R = np.eye(4)
    R[:2, :2] = [[c, -s], [s, c]]
    R[:3, 3] = [1.5, -0.7, 0.3]
    # a rigid transform comes back as it is, with no stretch along PE
    rigid, stretch = sucor_eddy._decompose_affine(R, 0)
    assert_allclose(rigid, R, atol=1e-6)
    assert abs(stretch) < 1e-6

    # a stretch along PE is not part of the rigid transform
    A = np.eye(4)
    A[0, 0] = 1.08
    rigid, stretch = sucor_eddy._decompose_affine(A, 0)
    assert_allclose(stretch, 0.08, atol=1e-6)
    assert_allclose(rigid[:3, :3], np.eye(3), atol=1e-6)


def test_joint_resample():
    vol = _blob((20, 22, 18))
    zero = np.zeros_like(vol)
    out = sucor_eddy._joint_resample(vol, zero, zero, np.eye(4), 0)
    inside = (slice(2, -2),) * 3
    assert_allclose(out[inside], vol[inside], atol=1e-6)

    # a volume displaced by a constant along PE comes back with that field
    vol = _blob((24, 24, 20), seed=1)
    coords = np.indices(vol.shape, dtype=np.float64)
    coords[0] -= 1.7
    raw = map_coordinates(vol, coords, order=1, mode="nearest")
    field = np.full_like(vol, 1.7)
    out = sucor_eddy._joint_resample(raw, field, np.gradient(field, axis=0), None, 0)
    inside = (slice(3, -3),) * 3
    assert np.corrcoef(out[inside].ravel(), vol[inside].ravel())[0, 1] > 0.99


def test_joint_resample_matches_separate_interpolations():
    # one pass of the kernel against the three interpolations it stands for
    rng = np.random.default_rng(3)
    shape = (14, 16, 12)
    vol = _blob(shape, seed=2)
    A = np.eye(4)
    A[:3, :3] += rng.normal(0, 0.02, (3, 3))
    A[:3, 3] = [0.6, -4.3, 2.1]  # some samples leave the volume
    for pe in range(3):
        field = gaussian_filter(rng.normal(0, 8, shape), 2.0)
        grad = np.ascontiguousarray(np.gradient(field, axis=pe))
        x = np.indices(shape, dtype=np.float64).reshape(3, -1)
        x = A[:3, :3] @ x + A[:3, 3:4]
        f_at = map_coordinates(field, x, order=1, mode="nearest")
        g_at = map_coordinates(grad, x, order=1, mode="nearest")
        x[pe] += f_at
        expected = map_coordinates(vol, x, order=1, mode="nearest") * np.abs(1 + g_at)
        out = sucor_eddy._joint_resample(vol, field, grad, A, pe)
        assert_allclose(out.reshape(-1), expected, rtol=1e-10, atol=1e-10)
        # without motion the field is read at the voxels
        x = np.indices(shape, dtype=np.float64).reshape(3, -1)
        x[pe] += field.reshape(-1)
        expected = map_coordinates(vol, x, order=1, mode="nearest")
        expected *= np.abs(1 + grad.reshape(-1))
        out = sucor_eddy._joint_resample(vol, field, grad, None, pe)
        assert_allclose(out.reshape(-1), expected, rtol=1e-12, atol=1e-12)


def test_joint_resample_composed_eddy_motion_susceptibility():
    # single-pass eddy + rigid motion + susceptibility matches exact chain-rule reference
    rng = np.random.default_rng(11)
    shape = (14, 16, 12)
    vol = _blob(shape, seed=9)
    A = np.eye(4)
    A[:3, :3] += rng.normal(0, 0.02, (3, 3))
    A[:3, 3] = [0.5, -1.2, 0.8]
    for pe in range(3):
        field = gaussian_filter(rng.normal(0, 6, shape), 2.0)
        grad = np.ascontiguousarray(np.gradient(field, axis=pe))
        eddy = gaussian_filter(rng.normal(0, 2, shape), 2.5)
        eddy_grad = np.ascontiguousarray(np.gradient(eddy, axis=pe, edge_order=2))

        for motion in (A, None):
            x = np.indices(shape, dtype=np.float64).reshape(3, -1)
            x[pe] += eddy.reshape(-1)
            if motion is not None:
                x = motion[:3, :3] @ x + motion[:3, 3:4]
            f_at = map_coordinates(field, x, order=1, mode="nearest")
            g_at = map_coordinates(grad, x, order=1, mode="nearest")
            x[pe] += f_at
            expected = (
                map_coordinates(vol, x, order=1, mode="nearest")
                * np.abs(1.0 + g_at)
                * np.abs(1.0 + eddy_grad.reshape(-1))
            )
            out = sucor_eddy._joint_resample(
                vol, field, grad, motion, pe, eddy=eddy, eddy_grad=eddy_grad
            )
            assert_allclose(out.reshape(-1), expected, rtol=1e-10, atol=1e-10)


def test_pullback():
    rng = np.random.default_rng(4)
    lines = rng.random((30, 17)) + 0.1
    cdf = sc._cdf_batch(lines)
    # no displacement: the lines come back
    assert_allclose(sucor_eddy._pullback(cdf, np.zeros_like(lines)), lines, atol=1e-12)
    # a shift by one voxel moves the lines by one voxel
    out = sucor_eddy._pullback(cdf, np.ones_like(lines))
    assert_allclose(out[:, :-1], lines[:, 1:], atol=1e-12)
    assert_allclose(out[:, -1], 0.0, atol=1e-12)
    # a field that keeps the line's ends in place conserves each line's sum
    # (an end edge moves with the interior edge next to it)
    u = gaussian_filter(rng.normal(0, 2.0, lines.shape), (0, 2.0))
    u[:, [0, 1, -2, -1]] = 0.0
    u[:, 2:-2] *= 0.3  # monotonic mapping
    out = sucor_eddy._pullback(cdf, u)
    assert_allclose(out.sum(1), lines.sum(1), rtol=1e-12)
    # a subset of the lines
    rows = np.array([3, 4, 11, 29])
    assert_equal(sucor_eddy._pullback(cdf, u, rows=rows), out[rows])


def test_gradient_normal_equations():
    rng = np.random.default_rng(5)
    warped = rng.random((12, 9))
    where = np.flatnonzero(rng.random(warped.size) < 0.6)
    basis = rng.normal(size=(where.size, 4))
    target = rng.random(where.size)
    normal, rhs = np.empty((4, 4)), np.empty(4)
    gradient_normal_equations(warped, where, basis, target, normal, rhs)
    A = np.gradient(warped, axis=1).reshape(-1)[where, None] * basis
    assert_allclose(normal, A.T @ A, rtol=1e-12)
    assert_allclose(rhs, A.T @ (target - warped.reshape(-1)[where]), rtol=1e-11)


def _rigid_problem():
    """A volume, and the same volume after a rigid motion and a displacement along
    PE that is linear in position: (static, moving, affine, motion, shear)."""
    static = np.zeros((40, 44, 36))
    static[6:-6, 6:-6, 6:-6] = _blob((28, 32, 24), seed=3) - 4.0
    static = gaussian_filter(static, 1.5)
    affine = np.diag([2.5, 2.5, 2.5, 1.0])
    affine[:3, 3] = [-40.0, -50.0, -30.0]
    center = affine[:3, :3] @ ((np.array(static.shape) - 1) / 2.0) + affine[:3, 3]
    motion = sucor_eddy._rigid_about(
        np.deg2rad([1.0, -2.0, 1.5]), np.array([1.0, -0.5, 0.8]), center
    )
    shear = np.array([0.01, 0.02, -0.015])
    # static(x) = (1 + shear[0]) * moving(motion @ (x + (shear @ (x - center)) * pe))
    grid = np.argwhere(np.ones(static.shape, dtype=bool))
    y = grid @ affine[:3, :3].T + affine[:3, 3]
    z = (y - motion[:3, 3]) @ motion[:3, :3]
    x = z - np.outer(((z - center) @ shear) / (1 + shear[0]), [1.0, 0.0, 0.0])
    vox = (x - affine[:3, 3]) / 2.5
    moving = map_coordinates(static, vox.T, order=3, mode="nearest")
    return static, moving.reshape(static.shape) / (1 + shear[0]), affine, motion, shear


def test_fit_volume_motion_with_a_linear_distortion():
    static, moving, affine, motion, _ = _rigid_problem()
    A = sucor_eddy._fit_volume_motion(moving, static, affine, 0)
    # the two transforms send the corners of the volume to the same places
    corners = np.array(
        [[i, j, k, 1.0] for i in (0, 39) for j in (0, 43) for k in (0, 35)]
    )
    world = corners @ affine.T
    assert_allclose(world @ A.T, world @ motion.T, atol=0.1)  # mm
    # nor does the brightness of the moving volume matter
    A = sucor_eddy._fit_volume_motion(3.0 * moving, static, affine, 0)
    assert_allclose(world @ A.T, world @ motion.T, atol=0.1)
    # identical volumes do not move
    A = sucor_eddy._fit_volume_motion(static, static, affine, 0)
    assert_allclose(A, np.eye(4), atol=1e-9)


def test_qspace_kernel_positive_definite_with_b0s():
    rng = np.random.default_rng(0)
    dirs = rng.standard_normal((3, 12))
    dirs /= np.linalg.norm(dirs, axis=0)
    dirs[:, :2] = 0.0
    bvals = np.array([0.0, 5.0] + [1000.0] * 10)
    theta, is_dir = sucor_eddy._angular_gram(dirs)
    K = sucor_eddy._qspace_kernel(theta, bvals, is_dir, 0.1, 1e6, 1.0)
    assert np.linalg.eigvalsh(K).min() > -1e-12


def test_lone_b0_is_not_moved_or_eddy_corrected():
    rng = np.random.default_rng(7)
    base = gaussian_filter(rng.standard_normal((20, 20, 14)), 2.5) + 5.0
    bvals = np.array([0.0] + [2500.0] * 7)
    dirs = rng.standard_normal((3, 8))
    dirs /= np.linalg.norm(dirs, axis=0)
    dirs[:, 0] = 0.0
    series = np.stack(
        [base * (1.0 - 0.6 * (b > 0)) + rng.normal(0, 0.02, base.shape) for b in bvals],
        axis=-1,
    )
    zero_field = np.zeros(base.shape, dtype=np.float64)
    out, _, _ = sucor_eddy.eddy_correct_series(
        series, bvals, dirs, zero_field, -3, n_iter=1, n_workers=1, verbose=False
    )
    assert_allclose(out[..., 0], series[..., 0].astype(np.float32), atol=1e-5)


def test_rigid_eddy_normal_equations():
    static, moving, affine, _, _ = _rigid_problem()
    grad = np.ascontiguousarray(np.gradient(moving))
    inverse = np.linalg.inv(affine)
    center = affine[:3, :3] @ ((np.array(static.shape) - 1) / 2.0) + affine[:3, 3]
    pe = np.array([1.0, 0.0, 0.0])
    threshold = 0.05 * static.max()
    A = sucor_eddy._rigid_about(np.array([0.01, 0.02, -0.01]), np.full(3, 0.7), center)
    shear = np.array([0.004, -0.002, 0.003])

    def reference(step):
        sub = static[::step, ::step, ::step]
        keep = sub > threshold
        x = (np.argwhere(keep) * step) @ affine[:3, :3].T + affine[:3, 3]
        r0 = x - center
        xp = (x + np.outer(r0 @ shear, pe)) @ A[:3, :3].T + A[:3, 3]
        v = (xp @ inverse[:3, :3].T + inverse[:3, 3]).T
        inside = np.all((v >= 0) & (v <= np.array(moving.shape)[:, None] - 1), axis=0)
        m = map_coordinates(moving, v, order=1, mode="nearest")
        gw = np.stack(
            [map_coordinates(g, v, order=1, mode="nearest") for g in grad], axis=1
        )
        gw = gw @ inverse[:3, :3]
        jac = 1.0 + shear @ pe
        along_pe = gw @ (A[:3, :3] @ pe)
        J = np.concatenate(
            [
                jac * np.cross(xp - center, gw),
                jac * gw,
                jac * along_pe[:, None] * r0 + np.outer(m, pe),
            ],
            axis=1,
        )[inside]
        u, t = (jac * m)[inside], sub[keep][inside]
        scale = (u @ t) / (u @ u)
        return scale**2 * (J.T @ J), -scale * (J.T @ (scale * u - t)), scale

    normal, rhs = np.empty((9, 9)), np.empty(9)
    for step in (1, 2):
        scale = rigid_eddy_normal_equations(
            moving, grad, static, step, threshold, affine, inverse, A, shear, pe,
            center, normal, rhs,
        )  # fmt: skip
        want_normal, want_rhs, want_scale = reference(step)
        assert_allclose(scale, want_scale, rtol=1e-12)
        assert_allclose(normal, want_normal, rtol=1e-9)
        assert_allclose(rhs, want_rhs, rtol=1e-9, atol=1e-9 * abs(want_rhs).max())


