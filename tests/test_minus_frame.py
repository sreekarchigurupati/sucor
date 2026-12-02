"""The PE- arm is corrected in its own frame (sucor(), Stage 5).

With inter-arm motion, the field is estimated in the PE+ frame (against a cubic resample
of the PE- arm) and is then resampled into the PE- arm's frame and applied to the raw PE-
data, so the returned PE- image has a single interpolation and is not moved onto the PE+
grid. ``_make_pair`` moves the distorted PE- arm across PE; a shift across PE commutes
with distortion along PE once the field moves with it, so the truth in the PE- frame is
the shifted phantom and the shifted field.
"""
import numpy as np
from scipy.ndimage import shift as ndshift

import sucor as S
from test_arm_alignment import VOX, _make_pair, _self_nrmse

MOTION = (0.0, -3.0, 4.0)                       # mm, no PE (axis 0) component


def _run(pair, **kw):
    plus, minus, _, _ = pair
    info = {}
    out = S.sucor(plus, minus, pe_axis=0, refine=True, voxel_sizes=VOX, verbose=False,
                  info_out=info, **kw)
    return out, info


def minus_on_plus(c2, info):
    """The returned PE- image moved onto the PE+ grid (identity without motion)."""
    return S.minus_to_plus(c2, info, VOX)


def test_minus_arm_is_corrected_in_its_own_frame():
    pair = _make_pair(motion_mm=MOTION)
    _, _, field, gt = pair
    (c1, c2, f, _), info = _run(pair)
    assert info.get("minus_affine") is not None, "Stage 0 must find the motion"
    shift_vox = np.array(MOTION) / np.array(VOX)
    gt_minus = ndshift(gt, shift_vox, order=1, mode="nearest")
    # the PE- image matches the anatomy where the PE- arm saw it, as well as the
    # PE+ image matches it in the PE+ frame
    e_minus, e_plus = _self_nrmse(c2, gt_minus), _self_nrmse(c1, gt)
    assert e_minus < 1.25 * e_plus, (e_minus, e_plus)
    assert e_minus < 0.5 * _self_nrmse(c2, gt), "PE- image was moved onto the PE+ grid"
    # the PE- field is the PE+ field moved with the head
    fm = info["field_minus"]
    f_shift = ndshift(f, shift_vox, order=1, mode="nearest")
    m = ndshift(field, shift_vox, order=1, mode="nearest") > 0.2 * field.max()
    assert np.corrcoef(fm[m], f_shift[m])[0, 1] > 0.99
    # and moved back onto the PE+ grid, the pair agrees
    assert _self_nrmse(c1, minus_on_plus(c2, info)) < 0.25


def test_still_pair_is_barely_moved():
    """No motion: Stage 0 finds next to none. (On this 40 x 46 x 34 phantom it reports about
    0.2 mm / 0.2 degrees, just above its rotation tolerance, so a PE- frame field may exist;
    on full-size images a still pair is left alone, see test_arm_alignment.)"""
    (c1, c2, f, _), info = _run(_make_pair())
    assert info["arm_alignment"]["total_trans_mm"] < 0.5
    assert info["arm_alignment"]["total_rot_deg"] < 0.5


def test_4d_minus_series_matches_its_b0():
    """Every PE- volume gets the PE- frame field, the same as the 3-D call."""
    plus, minus, field, gt = _make_pair(motion_mm=MOTION)
    (_, c2, _, _), _ = _run((plus, minus, field, gt))
    (_, c2_4d, _, _), _ = _run((np.stack([plus, 0.5 * plus], -1),
                                np.stack([minus, 0.5 * minus], -1), field, gt))
    assert np.allclose(c2_4d[..., 0], c2, rtol=1e-5, atol=1e-4)
    assert np.allclose(c2_4d[..., 1], 0.5 * c2, rtol=1e-4, atol=1e-3)


def test_minus_to_plus_handles_4d_and_still_pairs():
    plus, minus, field, gt = _make_pair(motion_mm=MOTION)
    info = {}
    S.sucor(plus, minus, pe_axis=0, refine=False, voxel_sizes=VOX, verbose=False, info_out=info)
    v = minus.astype(np.float32)
    on = S.minus_to_plus(np.stack([v, 2 * v], -1), info, VOX)
    assert on.shape == v.shape + (2,) and on.dtype == np.float32
    assert np.allclose(on[..., 1], 2 * on[..., 0], rtol=1e-5, atol=1e-3)
    assert np.allclose(on[..., 0], S.minus_to_plus(v, info, VOX))
    assert S.minus_to_plus(v, {}, VOX) is v and S.minus_to_plus(None, info, VOX) is None
