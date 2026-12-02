# SuCor: the method, stage by stage

SuCor estimates one scalar displacement field along the phase-encoding (PE) axis
from an opposite-PE b0 pair, then applies a mass-conserving CDF pullback with that
field to every volume of the (4-D) input. This document describes the method stage by
stage. For installation and commands see `README.md` and `USAGE.md`.

The field-estimation stages work with PE as the last axis: inputs are
`np.moveaxis`-ed so the PE axis becomes the trailing axis, and moved back only at
the end. Lines along the PE axis are indexed by "columns" (the cross-PE
multi-index). All math runs in `float64`; only volume application keeps the
original dtype.

The stages, numbered as in the paper, are: 0 (motion), 1 (gain), 2 (closed-form
transport), 3 (edge-preserving regularisation), 4 (refinement) and 5 (correction).
Eddy-current and
motion correction of a diffusion series (`--eddy`) is in `sucor_eddy.py`.

## Stage 0: inter-arm motion alignment (`estimate_arm_alignment_joint`)

The forward model assumes both arms image the same anatomy in the same position,
but they are separate acquisitions and the subject may move between them.
Susceptibility displacement is odd under a PE-polarity flip while bulk motion is
even, so the shared-field model cannot represent motion, and Stage 2 would
otherwise absorb it as spurious displacement. (Some methods handle this by estimating
movement jointly with the field.)

Registering the two raw arms cannot separate the two effects, because the odd
distortion itself pulls them apart. Stage 0 therefore estimates the motion together
with a smooth field: the rigid parameters of the PE- arm are optimised with the
field on the two coarse levels of Stage 4's schedule, starting from a zero field and
minimising the same CDF-SSD. At those levels the field is smooth and cannot imitate a
rigid motion, so the residual between the corrected arms identifies it. The field of
this step is discarded; only the motion is kept. Motion below 0.3 mm and 0.15° is
not applied.

- Five parameters: three rotations and the two translations across PE. A uniform
  translation `t` along PE is algebraically identical to adding `t` to the field and
  shifting the latent anatomy by `t/2`, so it is fixed at zero and left to the field;
  the residual is a global PE offset that any registration to a structural image
  removes. This gauge freedom belongs to the reversed-gradient formulation itself.
- Optimiser: the field takes heavy-ball steps (momentum 0.9, `STAGE0_MOMENTUM`);
  the rigid parameters are stepped by Adam (`JOINT_LR_ROT`, `JOINT_LR_TRANS`).
- Interpolation: the PE- arm is interpolated from the full-resolution grid at
  every level. Interpolating from the subsampled level's own grid adds a blur that is
  zero at zero motion and grows with the shift, which makes a still pair report about
  0.3° of rotation.
- Capture range: a level takes at most 240 rotation steps of about 0.034°, so
  roughly 8° per level. Rotations of that size between the two arms are outside what
  Stage 0 was validated for.

Disable with `align_arms=False` (`--no-align-arms`). See `tests/test_arm_alignment.py`.

## Stage 1: inter-arm gain (`estimate_arm_gain`)

The two arms are separate acquisitions, and their intensities differ by a smooth
multiplicative gain where the receive (and at 7 T transmit) profile differs between
them. Stage 2 normalises each column's mass, which absorbs the part of a gain that is
constant along the column; a gain that varies between columns survives a complete
correction and appears in the ratio of the two corrected images. Stage 1 runs
Stages 2 to 4 once on 2× block-averaged arms, forms `log(Î⁺/Î⁻)` within the head,
smooths it (24 mm FWHM, normalised convolution) and divides half of it out of each
input. The gain-matched images are used only to estimate the field. A gain that
varies along a column is indistinguishable from displacement within that column
and is not recovered. Disable with `harmonize_gain=False` (`--no-gain`).

## Stage 2: column-wise 1-D optimal transport (`compute_column_ot`)

For every cross-PE column the PE+ (`a`) and PE- (`b`) intensity profiles are treated
as 1-D non-negative measures along the PE axis. The signed half-displacement
field that maps each onto a common midpoint is computed by closed-form 1-D OT.

1. Validity gate. Per-column total mass `m_max = max(sum(a), sum(b))` is
   compared to a global percentile floor (`mass_floor_pct=1%` of non-empty
   columns). Columns below the floor are marked invalid and zero-filled.
2. Mass equalisation. Each column is rescaled to the per-column mean
   `mbar = (m_a + m_b)/2` so the two CDFs reach the same total: Brenier's
   1-D map is only well-defined for equal masses.
3. Symmetric midpoint construction. Forward and reverse OT maps `T_ab`,
   `T_ba` are obtained by inverse-CDF lookup (`_inverse_cdf_batch`,
   vectorised `searchsorted`). The midpoint density is
       ρ_mid = ½ (push_a((I+T_ab)/2) + push_b((I+T_ba)/2))
   then renormalised to `mbar`. This is McCann's 1-D displacement
   interpolation at t=½, computed symmetrically to suppress bias.
4. Edge-wise displacement. With `s_to_a`, `s_to_b` the maps from the
   midpoint to each side, the PE-axis edge displacement is
       u_edges = ½ (s_to_a − s_to_b)
   Voxel-centre displacements are obtained by averaging neighbouring edges.
5. Confidence weighting. Each column is multiplied by
   `line_conf = min(m_a, m_b) / max(m_a, m_b) ∈ [0,1]`, so the field of a column
   where one side is much weaker (CSF/air boundaries, signal dropout) is scaled
   smoothly toward zero.

Output: raw field `field0` (shape `(*cross_pe, n_pe)`), a per-column confidence
`line_conf`, and a boolean validity mask.

## Stage 3: cross-PE regularisation (Charbonnier variant)

The field is regularised across columns with an edge-preserving Charbonnier
penalty, minimised starting from the Stage 2 field (the energy is convex, so the
fixed point does not depend on the start). The regularisation strength is chosen by
the Morozov discrepancy principle so that the residual matches the cross-column
noise level measured from the Stage 2 field. Stage 3 runs on torch (multithreaded on
the CPU, or on CUDA).

### Charbonnier IRLS (`fast_charbonnier`)

The quadratic gradient penalty is replaced by the Charbonnier potential

    φ(t) = (2/δ) (√(δ² + t²) − δ),       φ′(t)/(2t) = 1 / (δ √(δ² + t²))

so that gradients smaller than δ behave quadratically (denoised) while larger
gradients pay only linear cost (edges preserved). The full energy is

    E(u) = ½‖u − u₀‖²_valid
         + Σᵢ λᵢ Σ φ(Dᵢ u)
         + ½ Σ_{i<j} √(λᵢ λⱼ) Σ φ(D_{ij}^± u)

with axial differences `Dᵢ` and the four diagonal differences
`D_{ij}^±` (`_diagonal_difference_views`, scaled by 1/√2 so the discrete operator is
isotropic). The PE-direction penalty is up-weighted by the squared MAD-noise
ratio: `λ_pe = λ_perp · (σ_pe / σ_perp)²`. With σ_pe > σ_perp this strongly
penalises the PE direction, because almost all of the useful spatial structure of
the field lies cross-PE and PE-direction structure is mostly noise.

The solver is half-quadratic ARTUR with FFT-preconditioned CG. Each outer step:

1. Compute IRLS weights `Wᵢ = w(Dᵢu)`, `W_{ij}^± = w(D_{ij}^± u)` from the
   current iterate.
2. Form the weighted-quadratic normal-equation operator
       A u = (B_data + Σᵢ λᵢ DᵢᵀWᵢDᵢ + ½ Σ √(λᵢλⱼ) D_{ij}ᵀ W_{ij} D_{ij}) u
   as a function that applies it (`_apply_reweighted_operator`); the matrix is
   never assembled.
3. Preconditioner. Replace each weight by its spatial mean to get a
   constant-coefficient operator that is exactly diagonal in Fourier space:

       K(k) = 1 + Σᵢ λᵢ ⟨Wᵢ⟩ · 2(1 − cos kᵢ)
                + ½ Σ_{i<j} √(λᵢλⱼ) [⟨W_{ij}^+⟩(1 − cos(kᵢ+kⱼ))
                                    + ⟨W_{ij}^−⟩(1 − cos(kᵢ−kⱼ))]

   Applying `M⁻¹ = F⁻¹ (1/K) F` is two FFTs per iteration. Because the true
   weights are smooth (the Charbonnier weight is bounded and slowly varying),
   this is a near-optimal preconditioner and CG converges in 3 to 5 iterations.
4. Run preconditioned CG (`_torch_conjugate_gradient`) with `rtol=1e-4` and at most
   20 iterations, warm-started from the previous iterate.

Closed-form λ via L2 Morozov (`_morozov_smoothing_strength`). λ_perp is picked once
on the constant-weight (L2) problem by FFT-domain bisection, where each trial is a
single `F⁻¹(F u₀ / K(k))` divide, so no Morozov search has to wrap full ARTUR runs.
The target is the MAD-estimated cross-PE gradient noise `σ_perp`
(`_estimate_field_noise` + `_cross_pe_grad_std`). Empirically the L2-optimal λ
transfers to the Charbonnier problem because the IRLS weight mean tracks an
L2-equivalent regularisation strength.

Outer iterations. Five (`TUNE["s3_artur"]`), starting from the Stage 2 field, with
an early stop on RMS change `< 1e-5`. Edge threshold `δ = τ · σ_perp`, τ=1.5, places
the quadratic/linear knee one-and-a-half noise standard deviations above zero.

## Stage 4: fluid CDF-SSD refinement (`fluid_refine`)

Optimal transport plus regularisation gives a noise-optimal field that is blind to
image intensity: it sees only mass redistribution along columns. Stage 4 refines
it by minimising an SSD between the two CDF-corrected sides.

Loss. A differentiable mass-conserving CDF pullback (`_pullback_cached`)
maps `a` and `b` through `±u` and the SSD is

    L(u) = ‖CDF_pullback(a, +u) − CDF_pullback(b, −u)‖² / (4 N n).

Edge displacements are obtained by linear interpolation of voxel-centre `u`; the
two edges at the ends of a line take the displacement of the edge next to them.
The edge lookup inside the pullback carries no gradient, so gradients flow through
the linear interpolation weight only. The gradient is written out explicitly and
evaluated in blocks of PE lines on threads.

Optimiser. Gradient descent with fluid (Gaussian) regularisation of the step,
anisotropic with a smaller σ along PE (σ_cross > σ_pe), and heavy-ball
momentum: the step direction is `m ← 0.95·m + g` (`stage4_momentum`). The step size
is normalised to a per-iteration maximum displacement (`max_step` in voxels). Every
`denoise_every=10` steps an edge-aware (Perona-Malik) diffusion denoises the field.

Multi-scale schedule (`FLUID_SCHEDULE`):

| ss | FWHM mm | steps | σ_cross | σ_pe | max_step |
|----|---------|-------|---------|------|----------|
| 2  | 4.0     | 60    | 3.0     | 1.0  | 0.4      |
| 2  | 2.0     | 60    | 2.0     | 0.8  | 0.3      |
| 1  | 1.0     | 100   | 1.5     | 0.5  | 0.2      |
| 1  | 0.0     | 120   | 1.0     | 0.3  | 0.15     |

Block-mean subsampling, Gaussian smoothing, trilinear up-sampling between
levels. The field is rescaled by `1/ss` going down and by `ss` coming up, so
that voxel units are preserved.

Stopping. A level runs until the SSD has not improved by 0.1% (relative) for 15
steps (`stage4_patience`), and at most four times the schedule's step count: the
number of steps is set by convergence, not by the schedule.

Invertibility. The pile-up side of a correction requires `|∂u/∂PE| < 1`; beyond
it the mapping of one arm folds. After the last level the field is projected, line by
line, onto `|∂u/∂PE| ≤ 1 − FOLD_EPS` (`_remove_folds`, `FOLD_EPS = 0.01`), the
closest field in the least-squares sense that satisfies the bound.
`info_out["stage4"]["fold_lines"]` is the number of PE lines the projection changed.

## Stage 5: mass-conserving CDF pullback (`_apply_field_to_4d`)

The final 3-D field is applied to every volume of the (4-D) PE+ and PE- inputs.
One field serves all of them, because the susceptibility distortion is structural
and shared across the diffusion series.

For each PE column with field `u`,

    a_corr(x) = a(x + u(x)) · |1 + ∂u/∂x|       (CDF pullback of edges + u)
    b_corr(x) = b(x − u(x)) · |1 − ∂u/∂x|

implemented as `_pullback_batch`: linear interpolation of the per-edge CDF
at shifted edge positions, then differencing. This is exactly mass-conserving
to floating-point precision (the CDF at the volume edges is unchanged by the
interpolation) and handles singular Jacobians without special cases.

The interpolation indices and weights are computed once per arm and reused for every
volume; `_plan_workers` sizes the worker threads of the 4-D apply from available RAM.
With inter-arm motion the field is resampled into the PE- arm's frame and applied to
the raw PE- data (`info_out["field_minus"]`; `minus_to_plus()` moves the corrected
PE- image onto the PE+ grid). `resample="cubic"` uses a monotone
cubic interpolant of the CDF: sharper, still non-negative and sum-conserving.

Sum conservation holds for spin-echo EPI. In gradient-echo data such as BOLD the
signal of a voxel also depends on T2* dephasing within it, so signal that the
distortion compressed into a voxel is not the sum of what was spread out before.
For such data `jacobian_modulation=False` leaves the Jacobian factor out: the
pullback of each voxel is divided by the width of the interval it is drawn from, so
the output is the mean of the signal over that interval. The command line does this
for the BOLD series in `--mode fmri`; `--bold-jacobian` keeps the factor (spin-echo
BOLD).

## Notes on parameter choices

* τ_charb (Charbonnier edge knee) = 1.5: the knee is at 1.5 σ_perp.
  Below 1 the linear regime kicks in inside the noise band (under-smoothing);
  above 2 edges blur (over-smoothing).
* PE-axis weight `(σ_pe/σ_perp)²`: this is the unique scaling that makes
  the regulariser optimal under the assumption that the noise is anisotropic
  with the measured per-axis variances and the signal is isotropic, which makes
  it the Wiener-optimal anisotropy ratio.

## Tests

The unit tests (`uv run pytest`) pin the semantics of each stage and their
determinism: bit-identical output across repeated runs and thread counts on one
platform. The results of the evaluation against TOPUP are summarised in `README.md`.
