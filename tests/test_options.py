"""Stage 1 (inter-arm gain), the final projection of the field, and the arguments of sucor()."""
import numpy as np
import pytest

import sucor as S
from test_arm_alignment import VOX, _make_pair


def _run(plus, minus, **kw):
    info = {}
    out = S.sucor(plus, minus, pe_axis=0, refine=True, voxel_sizes=VOX, verbose=False, info_out=info, **kw)
    return out, info


def test_gain_ratio_recovers_a_smooth_log_gain():
    """The Stage-1 estimator's core: the masked, normalised-convolution smoothing of
    log(ca/cb) returns a smooth gain inside the head."""
    n = 64
    z, y, x = np.meshgrid(*[np.arange(n) - n / 2 + 0.5] * 3, indexing="ij")
    head = (x ** 2 + y ** 2 + z ** 2) < (0.4 * n) ** 2
    rng = np.random.default_rng(0)
    cb = np.where(head, 100.0 + rng.normal(0, 1, head.shape), 0.0)
    true = 0.2 * z / n
    ca = cb * np.exp(true)
    g = S._smooth_log_ratio(ca, cb, [2.0] * 3, fwhm_mm=12.0)
    core = (x ** 2 + y ** 2 + z ** 2) < (0.25 * n) ** 2
    assert np.sqrt(np.mean((g - true)[core] ** 2)) < 0.01


def test_gain_stage_runs_by_default_and_can_be_switched_off():
    plus, minus, _, _ = _make_pair()
    x = (np.arange(plus.shape[0]) - plus.shape[0] / 2.0) / plus.shape[0]
    minus = minus * np.exp(0.4 * x)[:, None, None]
    (_, _, f_on, _), on = _run(plus, minus)
    (_, _, f_off, _), off = _run(plus, minus, harmonize_gain=False)
    assert "arm_gain" in on and "arm_gain" not in off
    assert not np.array_equal(f_on, f_off)


def test_field_is_invertible_along_pe():
    """Stage 4 ends by projecting the field onto |du/dPE| < 1, so neither arm's mapping
    folds, also for a field steeper than that."""
    from test_arm_alignment import _distort, _phantom, _smooth_field
    gt = _phantom()
    field = _smooth_field(gt.shape, peak=9.0)                  # |du/dPE| up to about 1.1
    assert np.abs(np.diff(field, axis=0)).max() > 1.0
    info = {}
    _, _, f, _ = S.sucor(_distort(gt, field, -1), _distort(gt, field, +1), pe_axis=0, voxel_sizes=VOX,
                         verbose=False, align_arms=False, info_out=info)
    assert np.abs(np.diff(f, axis=0)).max() < 1.0
    assert info["stage4"]["fold_lines"] > 0


def test_a_misspelt_tune_key_is_rejected():
    plus, minus, _, _ = _make_pair()
    S.TUNE["no_such_constant"] = 1
    try:
        with pytest.raises(KeyError):
            S.sucor(plus, minus, pe_axis=0, voxel_sizes=VOX, verbose=False)
    finally:
        del S.TUNE["no_such_constant"]


def test_output_names_follow_the_input_files_or_the_prefix():
    stems = S._output_stems("data/sub-01_dir-AP_dwi.nii.gz", "data/sub-01_dir-PA_dwi.nii")
    assert stems == {"plus": "sub-01_dir-AP_dwi", "minus": "sub-01_dir-PA_dwi",
                     "pair": "sub-01_dir-AP_dwi"}
    assert S._output_stems("a.nii.gz", "b.nii.gz", "task_bold.nii.gz")["bold"] == "task_bold"
    assert S._output_stems("AP/dwi.nii.gz", "PA/dwi.nii.gz", "bold.nii.gz", prefix="sub-01") == {
        "plus": "sub-01_plus", "minus": "sub-01_minus", "bold": "sub-01_bold", "pair": "sub-01"}
    with pytest.raises(ValueError, match="--prefix"):
        S._output_stems("AP/dwi.nii.gz", "PA/dwi.nii.gz")


def test_without_jacobian_modulation_a_uniform_image_stays_uniform():
    # A stretched uniform image keeps its value when the Jacobian factor is left out, and is
    # scaled by the Jacobian when it is kept.
    n = 24
    field = np.zeros((6, 5, n))
    field[:] = 3.0 * np.sin(np.linspace(0, np.pi, n))          # du/dPE between -0.4 and 0.4
    flat = np.ones((6, 5, n), dtype=np.float32)
    series = np.stack([flat, 2 * flat], -1)
    edges = np.arange(n + 1, dtype=np.float64) - 0.5
    jac = S.compute_jacobian_map(field, n)
    inner = (slice(None), slice(None), slice(4, n - 4))          # away from the ends of the FOV
    for resample in ("linear", "cubic"):
        kept, kept_minus = S._apply_field_to_4d(series, series, field, 2, n, edges,
                                                resample=resample)
        plain, plain_minus = S._apply_field_to_4d(series, series, field, 2, n, edges,
                                                  resample=resample, jacobian_modulation=False)
        np.testing.assert_allclose(kept[..., 0][inner], jac[inner], atol=1e-5)
        np.testing.assert_allclose(kept_minus[..., 0][inner], (2 - jac)[inner], atol=1e-5)
        np.testing.assert_allclose(plain[..., 0][inner], 1.0, atol=1e-5)
        np.testing.assert_allclose(plain_minus[..., 1][inner], 2.0, atol=1e-5)


def test_a_series_and_a_single_reverse_b0_are_both_corrected():
    plus, minus, *_ = _make_pair()
    series = np.stack([plus, 0.5 * plus], -1)
    c_plus, c_minus, field, _ = S.sucor(series, minus, pe_axis=0, voxel_sizes=VOX, verbose=False)
    ref_plus, ref_minus, ref_field, _ = S.sucor(plus, minus, pe_axis=0, voxel_sizes=VOX,
                                                verbose=False)
    assert c_plus.shape == series.shape and c_minus.shape == minus.shape
    assert np.array_equal(field, ref_field) and np.array_equal(c_minus, ref_minus)
    assert np.array_equal(c_plus[..., 0], ref_plus)


def test_pe_axis_and_bold_direction_come_from_the_sidecars(tmp_path):
    import json

    def image(name, direction=None):
        path = tmp_path / f"{name}.nii.gz"
        if direction:
            (tmp_path / f"{name}.json").write_text(json.dumps({"PhaseEncodingDirection": direction}))
        return str(path)

    ap, pa, bold = image("ap", "j-"), image("pa", "j"), image("bold", "j")
    assert S._cli_pe_axis(None, None, ap, pa)[0] == 1
    assert S._cli_pe_axis(None, None, ap, pa, bold)[:2] == (1, "minus")
    assert S._cli_pe_axis(None, None, pa, ap, bold)[:2] == (1, "plus")
    assert S._cli_pe_axis(None, None, ap, image("bare"), bold)[:2] == (1, "minus")
    bare = image("x"), image("y")
    # in neither the sidecars nor the headers: the axis has to be given
    with pytest.raises(ValueError, match="Give --pe-axis"):
        S._cli_pe_axis(None, None, *bare)
    assert S._cli_pe_axis(2, "minus", *bare, image("z"))[:2] == (2, "minus")
    # an option wins over a sidecar that contradicts it, with a warning
    axis, _, source, warnings = S._cli_pe_axis(0, None, ap, pa)
    assert axis == 0 and source["axis"] == "--pe-axis" and "contradicts" in warnings[0]
    axis, side, _, warnings = S._cli_pe_axis(None, "plus", ap, pa, bold)
    assert (axis, side) == (1, "plus") and "--bold-pe plus contradicts" in warnings[0]
    assert S._cli_pe_axis(1, None, ap, image("lr", "i"))[0] == 1
    assert not S._cli_pe_axis(1, "minus", ap, pa, bold)[3]
    # sidecars that contradict each other stop the run only when no option settles it
    for bad in ((None, None, ap, image("lr2", "i")), (None, None, ap, image("ap2", "j-"))):
        with pytest.raises(ValueError, match="--pe-axis"):
            S._cli_pe_axis(*bad)


def test_pe_axis_comes_from_the_nifti_headers_without_sidecars(tmp_path):
    import json

    import nibabel as nib

    def image(name, phase=None):
        img = nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.float32), np.eye(4))
        img.header.set_dim_info(phase=phase)
        path = str(tmp_path / f"{name}.nii.gz")
        nib.save(img, path)
        return path

    bare, ap, lr = image("bare"), image("ap", 1), image("lr", 0)
    axis, _, source, _ = S._cli_pe_axis(None, None, bare, ap)
    assert axis == 1 and source["axis"] == "NIfTI header"
    with pytest.raises(ValueError, match="different PE axes"):
        S._cli_pe_axis(None, None, ap, lr)
    with pytest.raises(ValueError, match="Give --pe-axis"):
        S._cli_pe_axis(None, None, bare, bare)
    assert S._cli_pe_axis(2, None, ap, lr)[0] == 2
    # a sidecar comes before the headers
    (tmp_path / "ap.json").write_text(json.dumps({"PhaseEncodingDirection": "k"}))
    assert S._cli_pe_axis(None, None, ap, bare)[0] == 2
