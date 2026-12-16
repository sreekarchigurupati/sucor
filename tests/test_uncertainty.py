"""Tests for observability maps (compression, pileup_mask, misfit) and noise-perturbation uncertainty."""
import subprocess
import sys

import nibabel as nib
import numpy as np
import pytest

import sucor as S


def _synthetic_pair(shape=(24, 24, 16), pe_axis=0, amp=1.8, noise=0.02, seed=7):
    rng = np.random.default_rng(seed)
    g = np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij")
    r2 = sum(x ** 2 for x in g)
    truth = np.exp(-r2 / 0.35) * (1.0 + 0.25 * np.sin(4.0 * g[0]) * np.cos(3.0 * g[1]))
    field = amp * np.exp(-((g[0] - 0.15) ** 2 + g[1] ** 2 + g[2] ** 2) / 0.18)
    # Forward-distort with +/- field via _apply_field_to_4d (sign convention opposite to correction)
    f_last = np.moveaxis(-field, pe_axis, -1)
    a, b = S._apply_field_to_4d(truth, truth, f_last, pe_axis)
    a = np.clip(a + rng.normal(0.0, noise, shape), 0.0, None)
    b = np.clip(b + rng.normal(0.0, noise, shape), 0.0, None)
    return a, b, field


def test_field_compression_one_sided_no_dilution():
    """A 1-voxel step of 0.95 must register as 0.95 on both endpoints, not ~0.475."""
    f = np.zeros((10, 6, 6), dtype=np.float64)
    f[5:, :, :] = 0.95
    comp = S.field_compression(f, pe_axis=0)
    assert comp.shape == f.shape
    assert comp.dtype == np.float32
    assert np.isclose(comp[4, 3, 3], 0.95, atol=1e-5)
    assert np.isclose(comp[5, 3, 3], 0.95, atol=1e-5)
    assert comp[0, 3, 3] == 0.0

    # Also verify non-0 pe_axis
    f1 = np.moveaxis(f, 0, 1)
    comp1 = S.field_compression(f1, pe_axis=1)
    assert np.allclose(comp1, np.moveaxis(comp, 0, 1))


def test_estimate_uncertainty_observability_only():
    a, b, _ = _synthetic_pair()
    info = {}
    cp, cm, field, _ = S.sucor(a, b, pe_axis=0, voxel_sizes=[2.0, 2.0, 2.0],
                               align_arms=False, harmonize_gain=False,
                               info_out=info, verbose=False)
    res = S.estimate_uncertainty(
        a, b, field=field, corr_plus=cp, corr_minus=cm,
        pe_axis=0, voxel_sizes=[2.0, 2.0, 2.0],
        n_samples=0, pileup_threshold=0.85, info=info,
    )
    assert res["compression"].shape == a.shape
    assert res["pileup_mask"].shape == a.shape
    assert res["pileup_mask"].dtype == bool
    assert res["misfit"].shape == a.shape
    assert res["field_sd"] is None
    assert res["noise_sigma"] is None
    assert np.all(res["compression"] >= 0.0)
    assert np.all(res["misfit"] >= 0.0)
    assert np.array_equal(res["pileup_mask"], res["compression"] >= 0.85)


def test_estimate_uncertainty_sampling_deterministic():
    a, b, _ = _synthetic_pair(shape=(20, 20, 14), noise=0.03)
    kw = dict(
        pe_axis=0, voxel_sizes=[2.0, 2.0, 2.0], n_samples=3, seed=42,
        align_arms=False, harmonize_gain=False, refine=False,
    )
    r1 = S.estimate_uncertainty(a, b, **kw)
    r2 = S.estimate_uncertainty(a, b, **kw)
    assert r1["field_sd"].shape == a.shape
    assert r1["field_sd"].dtype == np.float32
    assert r1["noise_sigma"] > 0.0
    assert float(r1["field_sd"].max()) > 0.0
    assert np.array_equal(r1["field_sd"], r2["field_sd"])


def test_estimate_uncertainty_validation():
    a, b, _ = _synthetic_pair(shape=(12, 12, 8))
    with pytest.raises(ValueError, match="n_samples"):
        S.estimate_uncertainty(a, b, n_samples=1)
    with pytest.raises(ValueError, match="pileup_threshold"):
        S.estimate_uncertainty(a, b, pileup_threshold=0.0)
    with pytest.raises(ValueError, match="pileup_threshold"):
        S.estimate_uncertainty(a, b, pileup_threshold=1.2)
    for bad in (-1, 3, 5):
        with pytest.raises(ValueError, match="pe_axis"):
            S.estimate_uncertainty(a, b, pe_axis=bad)
        with pytest.raises(ValueError, match="pe_axis"):
            S.sucor(a, b, pe_axis=bad, verbose=False)
    for bad in (True, 1.5):
        with pytest.raises(TypeError, match="pe_axis"):
            S.estimate_uncertainty(a, b, pe_axis=bad)


def test_estimate_uncertainty_misfit_independent_of_field_scale():
    a, b, _ = _synthetic_pair(shape=(20, 20, 14), noise=0.02)
    kw = dict(
        pe_axis=0, voxel_sizes=[2.0, 2.0, 2.0],
        align_arms=False, harmonize_gain=False, refine=False,
    )
    obs_ref = S.estimate_uncertainty(a, b, **kw)
    for scale in (0.6, 1.5):
        obs_s = S.estimate_uncertainty(a, b, field_scale=scale, **kw)
        assert np.array_equal(obs_s["misfit"], obs_ref["misfit"])
        info_s = {}
        cp_s, cm_s, f_s, _ = S.sucor(
            a, b, field_scale=scale, info_out=info_s, verbose=False, **kw
        )
        assert np.array_equal(
            obs_s["compression"], S.field_compression(f_s, pe_axis=0)
        )
        obs_from_scaled = S.estimate_uncertainty(
            a, b, field=f_s, corr_plus=cp_s, corr_minus=cm_s,
            info=info_s, field_scale=scale, **kw
        )
        assert np.array_equal(obs_from_scaled["misfit"], obs_ref["misfit"])


def test_cli_observability_and_uncertainty(tmp_path):
    a, b, _ = _synthetic_pair(shape=(20, 20, 14), noise=0.03)
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    p_plus = tmp_path / "lr.nii.gz"
    p_minus = tmp_path / "rl.nii.gz"
    nib.save(nib.Nifti1Image(a.astype(np.float32), aff), p_plus)
    nib.save(nib.Nifti1Image(b.astype(np.float32), aff), p_minus)
    out = tmp_path / "out"
    cmd = [
        sys.executable, S.__file__,
        "--plus", str(p_plus), "--minus", str(p_minus),
        "--pe-axis", "0", "--no-align-arms", "--no-gain", "--no-refine",
        "--uncertainty", "2", "--pileup-threshold", "0.80",
        "--out-dir", str(out), "--prefix", "test",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    for suffix in ("compression", "pileup_mask", "misfit", "field_sd"):
        f = out / f"test_{suffix}.nii.gz"
        assert f.exists(), f"missing {f}"
        img = nib.load(f)
        assert img.shape == a.shape
    mask = np.asarray(nib.load(out / "test_pileup_mask.nii.gz").dataobj)
    assert set(np.unique(mask)).issubset({0, 1})
