"""Pin the index semantics of the CDF pullback's edge lookup.

The torch CDF pullback (`_pullback_cached` on `_cdf_lines`) locates each mapped edge in the original half-integer
edge grid. That lookup was once "optimised" from

    torch.searchsorted(orig_edges, me)            # side='left'

to the closed form ``floor(me + 0.5) + 1``, which is ``side='right'``. The two
agree in exact arithmetic but not in floating point: whenever ``me`` sits on or
within a rounding error of an edge, ``floor(me + 0.5)`` can land on the far
side of the integer boundary that the binary search resolves exactly. Ties are
not rare -- wherever the displacement is zero the mapped edges coincide with
the original grid exactly, so every edge in the background and at every zero
crossing of the field is a tie.

The consequence is not a rounding-level wobble. The perturbation feeds the
iterative fluid refinement, which amplifies it: on HCP subject 101006 the
end-to-end self-consistency NRMSE moved 0.19547 -> 0.19776 (+1.2%), which is
enough to break exact reproduction of every published cohort number.

This test pins the lookup against a reference that keeps the binary search, so
any future rewrite of the index arithmetic has to stay faithful to it.
"""
import pytest

torch = pytest.importorskip("torch")

from sucor import _cdf_lines, _pullback_cached


def _cdf_pullback_torch(rho, mapped_edges):
    """Stage 4's pullback of the lines ``rho`` through ``mapped_edges``."""
    n = rho.shape[1]
    return _pullback_cached(_cdf_lines(rho), mapped_edges, -0.5, n - 0.5)


def _reference_pullback(rho, mapped_edges):
    """The pullback with the edge lookup done by an exact binary search."""
    N, n = rho.shape
    dev = rho.device
    cdf = torch.zeros(N, n + 1, device=dev, dtype=rho.dtype)
    cdf[:, 1:] = torch.cumsum(torch.clamp(rho, min=0.0), dim=1)

    orig_edges = torch.arange(n + 1, device=dev, dtype=rho.dtype) - 0.5
    me = torch.clamp(mapped_edges, float(orig_edges[0]), float(orig_edges[-1]))

    with torch.no_grad():
        idx_r = torch.searchsorted(orig_edges, me.reshape(-1))
        idx_r = idx_r.reshape(N, n + 1).clamp(1, n).long()
    idx_l = idx_r - 1

    x_l, x_r = orig_edges[idx_l], orig_edges[idx_r]
    c_l = torch.gather(cdf, 1, idx_l)
    c_r = torch.gather(cdf, 1, idx_r)
    w = (me - x_l) / torch.clamp(x_r - x_l, min=1e-12)
    cdf_mapped = c_l + w * (c_r - c_l)
    return torch.abs(cdf_mapped[:, 1:] - cdf_mapped[:, :-1])


def _edges_from_displacement(u):
    """Cell-centre displacements -> mapped edge positions, as the pipeline does."""
    N, n = u.shape
    u_e = torch.empty(N, n + 1, dtype=u.dtype)
    u_e[:, 1:-1] = 0.5 * (u[:, :-1] + u[:, 1:])
    u_e[:, 0] = u[:, 0]
    u_e[:, -1] = u[:, -1]
    edges = (torch.arange(n + 1, dtype=u.dtype) - 0.5).unsqueeze(0)
    return edges + u_e


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_zero_displacement_is_an_exact_tie_everywhere(dtype):
    """u = 0 maps every edge exactly onto the grid: the all-ties worst case."""
    N, n = 64, 111
    g = torch.Generator().manual_seed(0)
    rho = torch.rand(N, n, generator=g, dtype=dtype) * 100.0
    me = _edges_from_displacement(torch.zeros(N, n, dtype=dtype))

    got = _cdf_pullback_torch(rho, me)
    want = _reference_pullback(rho, me)
    assert torch.equal(got, want), (
        f"max|diff| = {(got - want).abs().max().item():.3e} at zero displacement"
    )
    # With no displacement the pullback must return the input density
    # unchanged, up to the cancellation of differencing a cumulative sum: the
    # running total reaches ~1e4 here, so float32 carries ~eps*1e4 ~ 1e-3 of
    # absolute error into each difference. That is a property of the CDF
    # formulation, not of the edge lookup, which the equality above pins.
    atol = 5e-3 if dtype is torch.float32 else 1e-10
    assert torch.allclose(got, rho, atol=atol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_matches_binary_search_on_realistic_fields(dtype):
    """Smooth fields with integer-valued and near-integer displacements."""
    N, n = 96, 111
    g = torch.Generator().manual_seed(1)
    rho = torch.rand(N, n, generator=g, dtype=dtype) * 100.0
    x = torch.linspace(0, 6.28, n, dtype=dtype).unsqueeze(0)

    for amp in (0.0, 0.5, 1.0, 2.0, 3.0, 7.5):
        # amplitudes that put many edges exactly on half-integer boundaries
        u = amp * torch.sin(x).expand(N, n).contiguous()
        me = _edges_from_displacement(u)
        got = _cdf_pullback_torch(rho, me)
        want = _reference_pullback(rho, me)
        assert torch.equal(got, want), (
            f"amp={amp}: max|diff| = {(got - want).abs().max().item():.3e}"
        )


def test_mass_is_conserved():
    """The property the pullback exists to provide, independent of indexing."""
    N, n = 32, 111
    g = torch.Generator().manual_seed(2)
    rho = torch.rand(N, n, generator=g, dtype=torch.float64) * 100.0
    x = torch.linspace(0, 6.28, n, dtype=torch.float64).unsqueeze(0)
    u = 2.5 * torch.sin(x).expand(N, n).contiguous()
    out = _cdf_pullback_torch(rho, _edges_from_displacement(u))
    # Interior mass is preserved up to what the clamped end edges push off-grid.
    assert out.sum().item() == pytest.approx(rho.sum().item(), rel=2e-3)
