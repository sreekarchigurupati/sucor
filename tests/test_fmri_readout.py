"""fMRI mode of the command line, and rescaling the field for a different readout time."""
import json
import sys

import nibabel as nib
import numpy as np
import pytest

import sucor as S
from test_arm_alignment import VOX, _make_pair, _self_nrmse

AFFINE = np.diag([*VOX, 1.0])


@pytest.fixture(scope="module")
def fmri_inputs(tmp_path_factory):
    """A fieldmap pair and a two-volume BOLD series with the PE+ distortion, with sidecars."""
    d = tmp_path_factory.mktemp("fmri")
    plus, minus, field, truth = _make_pair()
    bold = np.stack([plus, 0.5 * plus], -1).astype(np.float32)
    for name, data, direction in (("fmap_plus", plus, "i"), ("fmap_minus", minus, "i-"),
                                  ("task_bold", bold, "i")):
        nib.Nifti1Image(np.asarray(data, np.float32), AFFINE).to_filename(d / f"{name}.nii.gz")
        (d / f"{name}.json").write_text(json.dumps({"PhaseEncodingDirection": direction}))
    return d, plus, truth, field


def _argv(d, out, *extra):
    return ["sucor", "--mode", "fmri", "--plus", str(d / "fmap_plus.nii.gz"),
            "--minus", str(d / "fmap_minus.nii.gz"), "--bold", str(d / "task_bold.nii.gz"),
            "--out-dir", str(d / out), *extra]


def test_fmri_corrects_the_bold_series_with_the_fieldmap_field(fmri_inputs, monkeypatch, capsys):
    d, plus, truth, field = fmri_inputs
    monkeypatch.setattr(sys, "argv", _argv(d, "out", "--bold-jacobian"))
    S.main()
    assert "PE axis 0 (sidecar), BOLD has the direction of --plus (sidecar)" in capsys.readouterr().out
    out = d / "out"
    assert sorted(p.name for p in out.iterdir()) == [
        "fmap_plus_field.nii.gz", "fmap_plus_jacobian.nii.gz", "task_bold_corrected.nii.gz"]
    corrected = np.asarray(nib.load(out / "task_bold_corrected.nii.gz").dataobj)
    assert corrected.shape == (*plus.shape, 2)
    # the corrected series is closer to the undistorted image than the input was
    assert _self_nrmse(corrected[..., 0], truth) < 0.6 * _self_nrmse(plus, truth)
    np.testing.assert_allclose(corrected[..., 1], 0.5 * corrected[..., 0], rtol=1e-4, atol=1e-3)
    estimated = np.asarray(nib.load(out / "fmap_plus_field.nii.gz").dataobj)
    head = truth > 0.08 * truth.max()
    assert np.corrcoef(estimated[head], field[head])[0, 1] > 0.8


def test_fmri_passes_the_bold_series_to_the_right_side_without_the_jacobian(fmri_inputs,
                                                                            monkeypatch):
    d, plus, _, _ = fmri_inputs
    seen = {}

    def fake(img_plus, img_minus, **kw):
        seen.update(kw)
        bold = kw["apply_plus"] if kw["apply_plus"] is not None else kw["apply_minus"]
        corrected = (bold, None) if kw["apply_plus"] is not None else (None, bold)
        return (*corrected, np.zeros(img_plus.shape), np.ones(img_plus.shape))

    monkeypatch.setattr(S, "sucor", fake)
    monkeypatch.setattr(sys, "argv", _argv(d, "stub-plus"))
    S.main()
    assert seen["apply_plus"].shape == (*plus.shape, 2) and seen["apply_minus"] is None
    assert seen["jacobian_modulation"] is False and seen["pe_axis"] == 0
    # an explicit --bold-pe wins over the sidecar
    monkeypatch.setattr(sys, "argv", _argv(d, "stub-minus", "--bold-pe", "minus",
                                           "--bold-jacobian"))
    S.main()
    assert seen["apply_plus"] is None and seen["apply_minus"].shape == (*plus.shape, 2)
    assert seen["jacobian_modulation"] is True


def test_readout_factor_from_options_and_sidecars(tmp_path):
    def image(name, readout=None):
        if readout is not None:
            (tmp_path / f"{name}.json").write_text(json.dumps({"TotalReadoutTime": readout}))
        return str(tmp_path / f"{name}.nii.gz")

    fmap, other, bold = image("fmap", 0.04), image("other"), image("bold", 0.06)
    bare = image("bare")
    # options
    scale, info = S._cli_field_scale("fmri", 0.05, 0.025, bare, bare, bare)
    assert scale == pytest.approx(0.5) and info["src_est"] == "flag"
    # sidecars: the pair for the estimate, the BOLD series for the data
    scale, info = S._cli_field_scale("fmri", None, None, other, fmap, bold)
    assert scale == pytest.approx(1.5) and info["src_app"] == "bold.json"
    # an option replaces its sidecar
    assert S._cli_field_scale("fmri", None, 0.02, fmap, other, bold)[0] == pytest.approx(0.5)
    # dmri: the data are the pair itself, so the factor is 1 and nothing is reported
    assert S._cli_field_scale("dmri", None, None, fmap, other, None) == (1.0, None)
    assert S._cli_field_scale("fmri", None, None, bare, bare, bare) == (1.0, None)
    for bad in (("fmri", None, None, fmap, other, bare),      # only the estimate is known
                ("fmri", None, 0.05, bare, bare, bare),       # only the data's is known
                ("fmri", 0.05, 0.0, bare, bare, bare)):       # not positive
        with pytest.raises(ValueError):
            S._cli_field_scale(*bad)


def test_field_scale_scales_the_field_that_is_applied():
    plus, minus, _, _ = _make_pair()
    kw = {"pe_axis": 0, "voxel_sizes": VOX, "verbose": False, "align_arms": False,
          "harmonize_gain": False}
    full_plus, _, full_field, _ = S.sucor(plus, minus, **kw)
    half_plus, _, half_field, _ = S.sucor(plus, minus, field_scale=0.5, **kw)
    np.testing.assert_allclose(half_field, 0.5 * full_field, atol=1e-9)
    # half the field moves the image half as far: the result lies between input and full correction
    moved_half = np.abs(half_plus - plus).mean()
    moved_full = np.abs(full_plus - plus).mean()
    assert 0.3 * moved_full < moved_half < 0.8 * moved_full


def test_sucor_bold_direct_api():
    plus, minus, _, _ = _make_pair()
    bold_4d = np.stack([plus, 0.9 * plus], axis=-1).astype(np.float32)
    kw = {"pe_axis": 0, "voxel_sizes": VOX, "verbose": False,
          "refine": False, "align_arms": False, "harmonize_gain": False}

    c_ge, f_ge, j_ge = S.sucor_bold(bold_4d, plus, minus, field_scale=0.6, **kw)
    assert c_ge.shape == bold_4d.shape
    assert c_ge.dtype == bold_4d.dtype
    assert f_ge.shape == plus.shape and j_ge.shape == plus.shape

    c_se, f_se, _ = S.sucor_bold(
        bold_4d, bold_4d[..., 0], minus, field_scale=0.6, jacobian_modulation=True, **kw
    )
    exp_se, _, exp_f, _ = S.sucor(bold_4d, minus, field_scale=0.6, **kw)
    np.testing.assert_array_equal(c_se, exp_se)
    np.testing.assert_array_equal(f_se, exp_f)

    # Minus polarity with inter-arm motion uses PE- frame field automatically
    from scipy.ndimage import shift as ndshift
    moved_minus = ndshift(minus, (0.0, -1.5, 2.0), order=1)
    info_b = {}
    c_m, f_m, j_m = S.sucor_bold(
        moved_minus, plus, moved_minus, pe_axis=0, bold_pe_direction="minus",
        voxel_sizes=VOX, jacobian_modulation=True, refine=False,
        harmonize_gain=False, verbose=False, info_out=info_b,
    )
    info_s = {}
    _, exp_m, exp_fp, _ = S.sucor(
        plus, moved_minus, pe_axis=0, voxel_sizes=VOX, refine=False,
        harmonize_gain=False, verbose=False, info_out=info_s,
    )
    np.testing.assert_array_equal(c_m, exp_m)
    np.testing.assert_array_equal(f_m, info_s["field_minus"])
    np.testing.assert_array_equal(info_b["field_plus"], exp_fp)
    assert j_m.shape == plus.shape

    with pytest.raises(ValueError, match="bold_pe_direction"):
        S.sucor_bold(plus, plus, minus, bold_pe_direction="invalid")
    with pytest.raises(ValueError, match="different grids"):
        S.sucor_bold(plus[:8, :8, :8], plus, minus)
