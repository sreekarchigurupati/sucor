"""Stage 3 (Charbonnier regularisation): bit-identical across repeat runs and torch
thread counts, and not the identity."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sucor


def _stage3_inputs(shape=(40, 36, 48), seed=1):
    """A Stage-2-like field (PE last): smooth displacement with a sharp step, line
    noise, and a few invalid columns."""
    rng = np.random.default_rng(seed)
    x, y, z = np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij")
    field = 3.0 * np.exp(-((x - 0.2) ** 2 + y ** 2) / 0.3) * np.tanh(4 * z)
    field[x > 0.5] += 1.5                               # an edge the penalty should keep
    field += 0.15 * rng.standard_normal(shape)
    valid = np.ones(shape, bool)
    valid[:3, :4, :] = False
    return field, valid


KW = {"tau": 1.5, "n_artur": 5, "cg_maxiter": 20}


def _run(threads=None):
    if threads is not None:
        torch.set_num_threads(threads)
    f0, valid = _stage3_inputs()
    return sucor.fast_charbonnier(f0, valid, init_field=f0, **KW)


def test_regulariser_changes_the_field():
    got = _run(1)
    f0, _ = _stage3_inputs()
    assert got.shape == f0.shape and got.dtype == np.float64
    assert np.sqrt(np.mean((got - f0) ** 2)) > 0.05


def test_torch_is_bit_identical_across_runs_and_threads():
    n0 = torch.get_num_threads()
    try:
        a = _run(1)
        b = _run(1)
        c = _run(4)
        assert np.array_equal(a, b)
        assert np.array_equal(a, c)
    finally:
        torch.set_num_threads(n0)


def test_torch_sum_is_independent_of_threads():
    x = torch.as_tensor(np.random.default_rng(0).standard_normal((37, 29, 41)))
    n0 = torch.get_num_threads()
    try:
        sums = []
        for n in (1, 3, 8):
            torch.set_num_threads(n)
            sums.append(float(sucor._torch_sum(x)))
        assert len(set(sums)) == 1
        assert abs(sums[0] - float(x.sum())) < 1e-9
    finally:
        torch.set_num_threads(n0)


def test_torch_median_matches_numpy():
    rng = np.random.default_rng(3)
    for n in (11, 12):
        v = rng.standard_normal(n)
        assert float(sucor._torch_median(torch.as_tensor(v))) == float(np.median(v))
