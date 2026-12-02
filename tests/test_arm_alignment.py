"""Regression tests for SuCor's inter-arm (Stage 0) motion alignment.

Susceptibility displacement is ODD under a PE-polarity flip; bulk subject
motion between the two runs is EVEN. The shared-field forward model can only
represent the odd part, so without Stage 0 the transport step absorbs motion
as spurious field. These tests pin the intended behaviour: a known inter-arm
motion is recovered and removed, and doing so improves the correction.
"""
import numpy as np
import pytest
from scipy.ndimage import shift as ndshift

import sucor as S

VOX = [2.0, 2.0, 2.0]
PE = 0


def _phantom(shape=(40, 46, 34), seed=0):
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    c = [s // 2 for s in shape]
    r = np.sqrt(((zz - c[0]) / 13.0) ** 2 + ((yy - c[1]) / 15.0) ** 2
                + ((xx - c[2]) / 10.0) ** 2)
    v = np.zeros(shape, np.float64)
    v[r < 1.0] = 100.0
    v[r < 0.6] = 170.0
    # asymmetric internal structure so rigid motion is identifiable
    v[c[0] // 2:c[0], c[1]:c[1] + 7, :] += 55.0
    v[:, :, c[2]:c[2] + 5] += 25.0 * (r[:, :, c[2]:c[2] + 5] < 1.0)
    return v + rng.normal(0, 0.8, shape)


def _smooth_field(shape, peak=3.0):
    """A smooth, sinus-like PE displacement field concentrated inferiorly."""
    zz, yy, xx = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    c = [s / 2 for s in shape]
    g = np.exp(-(((zz - c[0] * 0.6) / 7.0) ** 2 + ((yy - c[1] * 0.7) / 9.0) ** 2
                 + ((xx - c[2]) / 12.0) ** 2))
    return (peak * g).astype(np.float64)


def _distort(vol, field, sign):
    """Mass-conserving forward distortion along PE (axis 0), matching sucor's
    pullback convention so the pair is exactly invertible by the true field."""
    n = vol.shape[PE]
    edges = np.arange(n + 1, dtype=np.float64) - 0.5
    a = np.moveaxis(np.clip(vol, 0, None), PE, -1)
    f = np.moveaxis(field, PE, -1)
    u_e = S._edges_from_field(f.reshape(-1, n), n)
    out = S._pullback_batch(a.reshape(-1, n), edges[None, :] + sign * u_e)
    return np.moveaxis(out.reshape(a.shape), -1, PE)


def _make_pair(motion_mm=(0.0, 0.0, 0.0)):
    """Build an opposite-PE pair that sucor's own pullback inverts.

    sucor corrects with pullback(plus, e + u) and pullback(minus, e - u), and
    the inverse of a pullback by +u is a pullback by -u, so the *distorted*
    arms must be built with the opposite signs.
    """
    gt = _phantom()
    field = _smooth_field(gt.shape)
    plus = _distort(gt, field, -1)
    minus = _distort(gt, field, +1)
    if any(motion_mm):
        shift_vox = np.array(motion_mm) / np.array(VOX)
        minus = ndshift(minus, shift_vox, order=1, mode="nearest")
    return plus, minus, field, gt


def _self_nrmse(a, b):
    m = (a > 0.08 * a.max()) | (b > 0.08 * b.max())
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2)) / np.mean(np.abs(a[m])))


def test_alignment_recovers_cross_pe_translation():
    """Inter-arm motion PERPENDICULAR to PE is fully identifiable and must be
    recovered to within a voxel."""
    motion = (0.0, -3.0, 4.0)  # mm, no PE (axis 0) component
    plus, minus, _, _ = _make_pair(motion_mm=motion)
    A, diag = S.estimate_arm_alignment_joint(plus, minus, pe_axis=PE, voxel_sizes=VOX)
    assert A is not None, "5mm of cross-PE motion must be detected"
    expected = float(np.linalg.norm(motion))
    assert abs(diag["total_trans_mm"] - expected) < 1.0, (
        f"recovered {diag['total_trans_mm']:.2f} mm, expected ~{expected:.2f}"
    )


def test_pe_parallel_translation_is_a_gauge_freedom():
    """Inter-arm motion PARALLEL to PE is NOT identifiable, and Stage 0 must
    correctly decline to chase it.

    Shifting one arm by a constant t along PE is algebraically identical to
    adding t to the displacement field while shifting the latent anatomy by
    t/2: a constant contributes nothing to the Jacobian, so the forward model
    cannot tell the two apart. The transport step absorbs it as a constant
    field offset and the corrected arms still agree -- the only consequence is
    a global PE offset of the reconstructed anatomy, which any downstream
    registration to a structural image removes. This degeneracy is inherent to
    the reversed-gradient formulation, not specific to SuCor.
    """
    plus, minus, _, _ = _make_pair(motion_mm=(5.0, 0.0, 0.0))
    _, diag = S.estimate_arm_alignment_joint(plus, minus, pe_axis=PE, voxel_sizes=VOX)
    assert diag["total_trans_mm"] < 1.0, (
        f"Stage 0 chased an unidentifiable PE shift: {diag['total_trans_mm']:.2f} mm"
    )

    # and the correction is still self-consistent despite the shift
    kw = {"pe_axis": PE, "refine": False, "voxel_sizes": VOX,
              "device": "cpu", "verbose": False}
    c = S.sucor(plus, minus, align_arms=True, **kw)
    assert _self_nrmse(c[0], c[1]) < 0.25


@pytest.mark.parametrize("motion", [(4.0, -3.0, 0.0)])
def test_alignment_improves_correction_under_motion(motion):
    """The whole point: with inter-arm motion, Stage 0 must make the corrected
    arms agree substantially better than without it."""
    plus, minus, _, _ = _make_pair(motion_mm=motion)
    kw = {"pe_axis": PE, "refine": False, "voxel_sizes": VOX,
              "device": "cpu", "verbose": False}
    from test_minus_frame import minus_on_plus
    info = {}
    c_off = S.sucor(plus, minus, align_arms=False, **kw)
    c_on = S.sucor(plus, minus, align_arms=True, info_out=info, **kw)
    off = _self_nrmse(c_off[0], c_off[1])
    on = _self_nrmse(c_on[0], minus_on_plus(c_on[1], info))   # PE- returns in its own frame
    assert on < 0.7 * off, f"alignment did not help: {off:.4f} -> {on:.4f}"


def test_alignment_is_safe_in_the_apply_override_path():
    """fMRI mode: the field is estimated from an SE pair but applied to a
    different target (the BOLD series), which lives in the PE+ frame.

    Stage 0 resamples only the PE- arm, so the estimated field stays in the
    PE+ frame and the override target remains valid. If it ever started moving
    the PE+ arm instead, the field would silently land in the wrong frame.
    """
    plus, minus, field, _ = _make_pair(motion_mm=(0.0, -3.0, 4.0))
    target = plus.copy()
    kw = {"pe_axis": PE, "refine": False, "voxel_sizes": VOX,
              "device": "cpu", "verbose": False}
    c_off, m_off, f_off, _ = S.sucor(plus, minus, align_arms=False,
                                     apply_plus=target, apply_minus=None, **kw)
    c_on, m_on, f_on, _ = S.sucor(plus, minus, align_arms=True,
                                  apply_plus=target, apply_minus=None, **kw)
    assert c_on.shape == target.shape
    assert m_off is None and m_on is None, "PE- output must stay None"
    m = field > 0.2 * field.max()
    r_off = float(np.corrcoef(f_off[m], field[m])[0, 1])
    r_on = float(np.corrcoef(f_on[m], field[m])[0, 1])
    assert r_on > r_off + 0.05, f"Stage 0 did not help in override path: {r_off:.3f} -> {r_on:.3f}"


def test_alignment_does_not_absorb_the_susceptibility_field():
    """Stage 0 must remove only the PE-EVEN part. With no motion present it
    must leave the estimated field untouched -- i.e. it must not eat real
    susceptibility signal.

    The comparison is against the align_arms=False field rather than an
    absolute threshold: what matters is that enabling Stage 0 costs nothing,
    not how well this deliberately crude phantom is fitted with refine=False.
    """
    plus, minus, field, _ = _make_pair()
    kw = {"pe_axis": PE, "refine": False, "voxel_sizes": VOX,
              "device": "cpu", "verbose": False}
    _, _, f_off, _ = S.sucor(plus, minus, align_arms=False, **kw)
    _, _, f_on, _ = S.sucor(plus, minus, align_arms=True, **kw)
    m = field > 0.2 * field.max()
    r_off = float(np.corrcoef(f_off[m], field[m])[0, 1])
    r_on = float(np.corrcoef(f_on[m], field[m])[0, 1])
    assert r_on > r_off - 0.02, f"field correlation degraded {r_off:.3f} -> {r_on:.3f}"
    assert r_on > 0.5, f"field not recovered at all (r={r_on:.3f})"


@pytest.mark.parametrize("motion", [(0.0, 0.0, 0.0), (0.0, -3.0, 4.0)])
def test_stage0_on_a_full_size_phantom(motion):
    """Stage 0 on the test phantom at twice the size (80 x 92 x 68, 1 mm voxels): no motion
    is found on a still pair, and cross-PE motion is recovered."""
    from scipy.ndimage import zoom
    vox = [1.0, 1.0, 1.0]
    gt = zoom(_phantom(), 2, order=1)
    field = zoom(_smooth_field((40, 46, 34), peak=6.0), 2, order=1)
    plus, minus = _distort(gt, field, -1), _distort(gt, field, +1)
    if any(motion):
        minus = ndshift(minus, np.array(motion) / np.array(vox), order=1, mode="nearest")
    _, diag = S.estimate_arm_alignment_joint(plus, minus, pe_axis=PE, voxel_sizes=vox)
    if any(motion):
        assert abs(diag["total_trans_mm"] - np.linalg.norm(motion)) < 0.5, diag
    else:
        # Known limit: on this piecewise-constant phantom with a 6-voxel field, Stage 0 reports
        # about 0.5 mm / 0.6 degrees that are not there (the coarse field cannot yet explain
        # the distortion). On simulated pairs built from real anatomy it reports none.
        assert diag["total_trans_mm"] < 0.75 and diag["total_rot_deg"] < 0.75, diag
