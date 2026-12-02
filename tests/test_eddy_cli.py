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
    assert kw_plus["n_iter"] == 2 and kw_plus["do_rigid"]
    # PE+ gets +field, PE- gets -field (positional: bvals, bvecs, field, pe, vox)
    assert np.all(a_plus[2] == 0.5) and np.all(a_minus[2] == -0.5)
    # the field is estimated from each arm's mean b0 (b-values 5 and 0 are both b0)
    plus_in, minus_in = calls["sucor_input"]
    np.testing.assert_allclose(plus_in, data["plus"][..., [0, 3]].mean(-1), rtol=1e-6)
    np.testing.assert_allclose(minus_in, data["minus"][..., [0, 3]].mean(-1), rtol=1e-6)
    for f in ("plus_eddy_corrected.nii.gz", "minus_eddy_corrected.nii.gz",
              "plus_eddy_rotated_bvecs", "minus_eddy_rotated_bvecs",
              "plus_corrected.nii.gz", "minus_corrected.nii.gz", "plus_field.nii.gz",
              "plus_jacobian.nii.gz"):
        assert (d / "out" / f).exists()


def test_eddy_iters_is_passed_through(cli_inputs, monkeypatch):
    d, _ = cli_inputs
    calls = {}
    monkeypatch.setattr(sucor, "sucor", _stub_sucor(calls))
    monkeypatch.setattr(sucor_eddy, "eddy_correct_series", _stub_eddy(calls))
    monkeypatch.setattr(sys, "argv", _argv(d, "--eddy-iters", "3"))
    sucor.main()
    assert all(kw["n_iter"] == 3 for _, kw in calls["eddy"])


def test_pair_moves_the_minus_series_into_the_plus_frame(monkeypatch):
    rng = np.random.default_rng(1)
    vox = [1.25, 1.25, 1.25]
    plus = rng.random((*SHAPE, 3)).astype(np.float32)
    minus = rng.random((*SHAPE, 3)).astype(np.float32)
    A = np.eye(4)
    A[1, 3] = 1.7                                         # 1.7 mm cross-PE translation
    seen = []
    monkeypatch.setattr(sucor_eddy, "eddy_correct_series",
                        lambda s, *a, **kw: (seen.append(s) or (s, np.zeros((3, 3)), {})))
    args = (plus, minus, BVALS[:3], BVECS[:, :3], BVALS[:3], BVECS[:, :3], np.zeros(SHAPE), 0, vox,
            np.eye(4))
    sucor_eddy.eddy_correct_pair(*args, minus_affine=A.tolist())
    assert seen[0] is plus
    for k in range(3):
        expect = sucor._apply_world_affine(minus[..., k].astype(np.float64), A, SHAPE, vox)
        np.testing.assert_allclose(seen[1][..., k], expect.astype(np.float32))
    seen.clear()
    sucor_eddy.eddy_correct_pair(*args, minus_affine=None)
    assert seen[1] is minus                                  # no motion: series as acquired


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
