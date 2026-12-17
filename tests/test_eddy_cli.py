"""`--eddy` runs the data-driven method of sucor_eddy.py on both arms."""
import sys

import nibabel as nib
import numpy as np
import pytest

import sucor
import sucor_eddy

SHAPE = (12, 14, 10)
BVALS = np.array([5.0, 1000.0, 1000.0, 0.0, 1000.0])
BVECS = np.array([[0, 1, 0, 0, 0.6], [0, 0, 1, 0, 0.8], [0, 0, 0, 0, 0]], float)


@pytest.fixture
def cli_inputs(tmp_path):
    rng = np.random.default_rng(0)
    aff = np.diag([1.25, 1.25, 1.25, 1.0])
    paths = {}
    for tag in ("plus", "minus"):
        data = (rng.random((*SHAPE, BVALS.size)) * 100).astype(np.float32)
        nib.Nifti1Image(data, aff).to_filename(tmp_path / f"{tag}.nii.gz")
        np.savetxt(tmp_path / f"{tag}.bval", BVALS[None])
        np.savetxt(tmp_path / f"{tag}.bvec", BVECS)
        paths[tag] = data
    return tmp_path, paths


def _stub_sucor(calls):
    def fake(plus, minus, **kw):
        calls["sucor_input"] = (plus.copy(), minus.copy())
        return plus, minus, np.full(plus.shape, 0.5), np.ones(plus.shape)
    return fake


def _stub_eddy(calls):
    def fake(series, *a, **kw):
        calls.setdefault("eddy", []).append((a, kw))
        return np.zeros(series.shape, np.float32), np.zeros((3, series.shape[-1])), {}
    return fake


def _argv(d, *extra):
    return ["sucor", "--plus", str(d / "plus.nii.gz"), "--minus", str(d / "minus.nii.gz"),
            "--out-dir", str(d / "out"), "--pe-axis", "0", "--eddy",
            "--bvals-plus", str(d / "plus.bval"), "--bvecs-plus", str(d / "plus.bvec"),
            "--bvals-minus", str(d / "minus.bval"), "--bvecs-minus", str(d / "minus.bvec"), *extra]


def test_eddy_runs_the_data_driven_method_on_both_arms(cli_inputs, monkeypatch):
    d, data = cli_inputs
    calls = {}
    monkeypatch.setattr(sucor, "sucor", _stub_sucor(calls))
    monkeypatch.setattr(sucor_eddy, "eddy_correct_series", _stub_eddy(calls))
    monkeypatch.setattr(sys, "argv", _argv(d))
    sucor.main()
    (a_plus, kw_plus), (a_minus, kw_minus) = calls["eddy"]
    assert kw_plus["n_iter"] == 2 and kw_plus["correct_motion"]
    # PE+ gets +field, PE- gets -field (positional: bvals, bvecs, field, pe, vox)
    assert np.all(a_plus[2] == 0.5) and np.all(a_minus[2] == -0.5)
    # the field is estimated from each arm's mean b0 (b-values 5 and 0 are both b0)
    plus_in, minus_in = calls["sucor_input"]
    np.testing.assert_allclose(plus_in, data["plus"][..., [0, 3]].mean(-1), rtol=1e-6)
    np.testing.assert_allclose(minus_in, data["minus"][..., [0, 3]].mean(-1), rtol=1e-6)
    for f in ("plus_corrected.nii.gz", "minus_corrected.nii.gz",
              "plus_corrected.bvec", "minus_corrected.bvec",
              "plus_corrected.bval", "minus_corrected.bval",
              "plus_field.nii.gz", "plus_jacobian.nii.gz"):
        assert (d / "out" / f).exists()
    assert not (d / "out" / "plus_eddy_corrected.nii.gz").exists()
    assert not (d / "out" / "minus_eddy_corrected.nii.gz").exists()
    assert nib.load(d / "out" / "plus_corrected.nii.gz").shape == data["plus"].shape
    assert nib.load(d / "out" / "minus_corrected.nii.gz").shape == data["minus"].shape
    np.testing.assert_allclose(np.loadtxt(d / "out" / "plus_corrected.bval"), BVALS)
    np.testing.assert_allclose(np.loadtxt(d / "out" / "minus_corrected.bval"), BVALS)


def test_eddy_iters_is_passed_through(cli_inputs, monkeypatch):
    d, _ = cli_inputs
    calls = {}
    monkeypatch.setattr(sucor, "sucor", _stub_sucor(calls))
    monkeypatch.setattr(sucor_eddy, "eddy_correct_series", _stub_eddy(calls))
    monkeypatch.setattr(sys, "argv", _argv(d, "--eddy-iters", "3"))
    sucor.main()
    assert all(kw["n_iter"] == 3 for _, kw in calls["eddy"])


def test_eddy_auto_discovers_sibling_bvals_bvecs(cli_inputs, monkeypatch):
    d, _ = cli_inputs
    calls = {}
    monkeypatch.setattr(sucor, "sucor", _stub_sucor(calls))
    monkeypatch.setattr(sucor_eddy, "eddy_correct_series", _stub_eddy(calls))
    monkeypatch.setattr(
        sys,
        "argv",
        ["sucor", "--plus", str(d / "plus.nii.gz"), "--minus", str(d / "minus.nii.gz"),
         "--out-dir", str(d / "out_auto"), "--pe-axis", "0", "--eddy"],
    )
    sucor.main()
    assert len(calls["eddy"]) == 2
    assert (d / "out_auto" / "plus_corrected.nii.gz").exists()
    assert (d / "out_auto" / "minus_corrected.bvec").exists()


def test_pair_passes_minus_series_raw_with_prealign_for_single_interpolation(monkeypatch):
    rng = np.random.default_rng(1)
    vox = [1.25, 1.25, 1.25]
    plus = rng.random((*SHAPE, 3)).astype(np.float32)
    minus = rng.random((*SHAPE, 3)).astype(np.float32)
    A = np.eye(4)
    A[1, 3] = 1.7                                         # 1.7 mm cross-PE translation
    seen = []
    monkeypatch.setattr(
        sucor_eddy,
        "eddy_correct_series",
        lambda s, *a, **kw: (seen.append((s, kw.get("prealign"))) or (s, np.zeros((3, 3)), {})),
    )
    args = (plus, minus, BVALS[:3], BVECS[:, :3], BVALS[:3], BVECS[:, :3], np.zeros(SHAPE), 0, vox,
            np.eye(4))
    sucor_eddy.eddy_correct_pair(*args, minus_affine=A.tolist())
    assert seen[0][0] is plus and seen[0][1] is None
    assert seen[1][0] is minus                            # raw PE- series: interpolated only once
    np.testing.assert_allclose(seen[1][1], sucor._voxel_affine(A, vox))
    seen.clear()
    sucor_eddy.eddy_correct_pair(*args, minus_affine=None)
    assert seen[1][0] is minus and seen[1][1] is None


def test_cli_grid_check_int16_preservation_and_no_eager_upcast(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    for name in ("plus.nii.gz", "minus.nii.gz"):
        img = nib.Nifti1Image(rng.integers(0, 30000, (*SHAPE, 2), dtype=np.int16), aff)
        img.header.set_zooms((2.0, 2.0, 2.0, 2.4))
        img.to_filename(tmp_path / name)
    seen_dtypes = []

    def fake_sucor(plus, minus, **kw):
        seen_dtypes.extend([plus.dtype, minus.dtype])
        # Values exceed int16 max (32767) and have fractional parts: nibabel
        # must preserve int16 on disk via scl_slope/scl_inter without clipping.
        return (
            plus.astype(np.float32) * 1.5 + 0.25,
            minus.astype(np.float32) * 1.5 + 0.25,
            np.zeros(SHAPE, np.float32),
            np.ones(SHAPE, np.float32),
        )

    monkeypatch.setattr(sucor, "sucor", fake_sucor)
    monkeypatch.setattr(
        sys, "argv",
        ["sucor", "--plus", str(tmp_path / "plus.nii.gz"), "--minus", str(tmp_path / "minus.nii.gz"),
         "--out-dir", str(tmp_path / "out"), "--pe-axis", "0"],
    )
    sucor.main()
    # Native int16 is passed through without an eager 4-D float32 copy
    assert seen_dtypes == [np.int16, np.int16]
    out_img = nib.load(tmp_path / "out" / "plus_corrected.nii.gz")
    assert out_img.get_data_dtype() == np.int16
    assert out_img.header.get_zooms()[3] == pytest.approx(2.4)
    out_data = out_img.get_fdata()
    assert out_data.max() > 32767.0
    assert np.any(out_data != np.rint(out_data))

    # Stage 5 pullback promotes int16 inputs to float32 without clamping >32767
    vol_i16 = np.full(SHAPE, 30000, dtype=np.int16)
    ramp = np.linspace(-1.5, 1.5, SHAPE[0], dtype=np.float32)[:, None, None]
    field = np.broadcast_to(ramp, SHAPE).copy()
    warped = sucor.apply_field(vol_i16, field, pe_axis=0, pe_direction="plus")
    assert warped.dtype == np.float32
    assert warped.max() > 32767.0

    # Shifted grid (> 0.1 mm) is refused
    shifted_aff = aff.copy()
    shifted_aff[0, 3] += 10.0
    nib.Nifti1Image(np.zeros((*SHAPE, 2), np.float32), shifted_aff).to_filename(tmp_path / "shifted.nii.gz")
    monkeypatch.setattr(
        sys, "argv",
        ["sucor", "--plus", str(tmp_path / "plus.nii.gz"), "--minus", str(tmp_path / "shifted.nii.gz"),
         "--out-dir", str(tmp_path / "out2"), "--pe-axis", "0"],
    )
    with pytest.raises(SystemExit):
        sucor.main()


def test_without_eddy_every_volume_of_both_series_is_corrected(cli_inputs, monkeypatch):
    d, data = cli_inputs
    calls = {}
    monkeypatch.setattr(sucor, "sucor", _stub_sucor(calls))
    monkeypatch.setattr(sys, "argv", ["sucor", "--plus", str(d / "plus.nii.gz"),
                                      "--minus", str(d / "minus.nii.gz"),
                                      "--out-dir", str(d / "out"), "--pe-axis", "0"])
    sucor.main()
    assert calls["sucor_input"][0].shape == data["plus"].shape
    out = nib.load(d / "out" / "plus_corrected.nii.gz")
    assert out.shape == data["plus"].shape
