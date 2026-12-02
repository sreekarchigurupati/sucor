"""The GPU paths (CUDA and Apple MPS). Each test is skipped where its device is missing, so
on a machine without a GPU this file tests nothing."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

import sucor as S
from test_arm_alignment import VOX, _make_pair, _self_nrmse

HAS = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available()}
cuda = pytest.mark.skipif(not HAS["cuda"], reason="no CUDA device")
mps = pytest.mark.skipif(not HAS["mps"], reason="no MPS device")
DEVICES = [pytest.param("cuda", marks=cuda), pytest.param("mps", marks=mps)]


KW = {"pe_axis": 0, "voxel_sizes": VOX, "verbose": False}


@pytest.fixture(scope="module")
def cpu_result():
    plus, minus, _, truth = _make_pair()
    return plus, minus, truth, S.sucor(plus, minus, align_arms=False, **KW)


@pytest.mark.parametrize("device", DEVICES)
def test_pipeline_on_a_gpu_agrees_with_the_cpu(device, cpu_result):
    # Stage 0 is off: on this small still phantom it reports motion near its tolerance, and
    # whether that is applied would then differ between the devices (see the next test).
    plus, minus, truth, (cpu_plus, cpu_minus, cpu_field, _) = cpu_result
    gpu_plus, gpu_minus, gpu_field, jacobian = S.sucor(plus, minus, align_arms=False,
                                                       device=device, **KW)
    # the field is close to the CPU's, not identical: rounding differences grow over Stage 4
    head = truth > 0.08 * truth.max()
    assert np.abs(gpu_field - cpu_field)[head].mean() < 0.1
    assert np.abs(gpu_field - cpu_field)[head].max() < 0.6
    assert jacobian.min() > 0 and jacobian.max() < 2
    # and it corrects as well
    assert _self_nrmse(gpu_plus, gpu_minus) < 1.2 * _self_nrmse(cpu_plus, cpu_minus)
    assert _self_nrmse(gpu_plus, truth) < 1.1 * _self_nrmse(cpu_plus, truth)


@pytest.mark.parametrize("device", DEVICES)
def test_stage0_on_a_gpu_finds_next_to_no_motion_in_a_still_pair(device, cpu_result):
    plus, minus, truth, _ = cpu_result
    info = {}
    gpu_plus, _, _, _ = S.sucor(plus, minus, device=device, info_out=info, **KW)
    assert info["arm_alignment"]["total_trans_mm"] < 0.5
    assert info["arm_alignment"]["total_rot_deg"] < 0.5
    assert _self_nrmse(gpu_plus, truth) < 0.6 * _self_nrmse(plus, truth)


@pytest.mark.parametrize("device", DEVICES)
def test_auto_picks_the_gpu(device):
    expected = "cuda" if HAS["cuda"] else "mps"
    assert S.resolve_device("auto").type == expected
    assert S.resolve_device(device).type == device


@pytest.mark.parametrize("device", DEVICES)
def test_gaussian_smoothing_on_a_gpu_matches_scipy(device):
    x = np.random.default_rng(0).standard_normal((20, 24, 18)).astype(np.float32)
    sigmas = (1.5, 0.0, 0.7)
    on_gpu = S._gaussian_filter_torch(torch.as_tensor(x, device=device), sigmas).cpu().numpy()
    with S._thread_context():
        on_cpu = S._gaussian_filter_threaded(x, sigmas)
    np.testing.assert_allclose(on_gpu, on_cpu, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_fluid_ssd_gradient_on_a_gpu_matches_the_cpu(device):
    plus, minus, field, _ = _make_pair()
    a, b, u = (np.ascontiguousarray(np.moveaxis(v, 0, -1), dtype=np.float32)
               for v in (plus, minus, 0.5 * field))

    def value_grad(dev):
        ssd = S._FluidSSD(torch.as_tensor(a, device=dev), torch.as_tensor(b, device=dev))
        with S._thread_context():
            value, grad = ssd.value_grad(torch.as_tensor(u, device=dev))
        return float(value), grad.cpu().numpy()

    cpu_value, cpu_grad = value_grad("cpu")
    gpu_value, gpu_grad = value_grad(device)
    assert gpu_value == pytest.approx(cpu_value, rel=1e-4)
    np.testing.assert_allclose(gpu_grad, cpu_grad, atol=1e-4 * np.abs(cpu_grad).max())


@cuda
@pytest.mark.parametrize("resample", ["linear", "cubic"])
@pytest.mark.parametrize("jacobian_modulation", [True, False])
@pytest.mark.parametrize("dtype", [np.float32, np.int16])
def test_stage5_on_cuda_matches_the_cpu(resample, jacobian_modulation, dtype):
    rng = np.random.default_rng(1)
    n = 24
    series = (rng.random((6, 5, n, 3)) * 1000).astype(dtype)
    field = np.broadcast_to(3.0 * np.sin(np.linspace(0, np.pi, n)), (6, 5, n)).copy()
    edges = np.arange(n + 1, dtype=np.float64) - 0.5
    kw = {"resample": resample, "jacobian_modulation": jacobian_modulation}
    cpu = S._apply_field_to_4d(series, series, field, 2, n, edges, **kw)
    gpu = S._apply_field_to_4d(series, series, field, 2, n, edges, device="cuda", **kw)
    for on_cpu, on_gpu in zip(cpu, gpu, strict=True):
        assert on_gpu.dtype == dtype and on_gpu.shape == series.shape
        # integers may round a value at .5 the other way
        np.testing.assert_allclose(on_gpu, on_cpu, atol=1 if dtype is np.int16 else 1e-3)
    # a single volume takes the same path
    one = S._apply_field_to_4d(series[..., 0], None, field, 2, n, edges, device="cuda", **kw)[0]
    np.testing.assert_allclose(one, cpu[0][..., 0], atol=1 if dtype is np.int16 else 1e-3)


@mps
def test_float64_work_stays_on_the_cpu_with_mps():
    # MPS has no float64, which Stage 3 needs
    assert S._float64_device("mps").type == "cpu"
    assert S._float64_device("cpu").type == "cpu"


@mps
def test_trilinear_interpolation_on_mps_matches_grid_sample():
    # MPS has no 3-D grid_sample, so SuCor interpolates itself there
    rng = np.random.default_rng(2)
    vol = torch.as_tensor(rng.random((9, 11, 7)), dtype=torch.float32)
    coords = torch.as_tensor(rng.uniform(-1.5, 11.5, (40, 3)), dtype=torch.float32)
    size = torch.as_tensor(vol.shape, dtype=torch.float32)
    grid = (2 * coords / (size - 1) - 1).flip(-1)
    expected = F.grid_sample(vol[None, None], grid[None, None, None], mode="bilinear",
                             padding_mode="zeros", align_corners=True)[0, 0, 0, 0]
    on_mps = S._sample_coords(vol.to("mps"), coords.to("mps")).cpu()
    np.testing.assert_allclose(on_mps.numpy(), expected.numpy(), atol=1e-5)
    np.testing.assert_allclose(S._trilinear_interpolate(vol, coords).numpy(), expected.numpy(),
                               atol=1e-5)
