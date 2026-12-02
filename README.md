# SuCor

SuCor corrects susceptibility distortion in echo-planar MRI. It takes a pair of
images acquired with opposite phase-encoding (PE) directions, estimates one
displacement field along the PE axis, and resamples every volume with that field so
that the total signal along each PE line is preserved. It works on diffusion and
functional data. It runs on the CPU, and its refinement step can use a GPU.

## What it handles

- Two diffusion series with opposite PE directions, or one series and a single
  reverse-PE b0, or just a b0 pair.
- A spin-echo fieldmap pair and a BOLD series (`--mode fmri`).
- Head motion between the two acquisitions, which is estimated together with the
  field.
- Optionally, eddy-current and motion correction of a diffusion series (`--eddy`),
  applied together with the susceptibility field in one resampling.
- Many subjects in parallel (`sucor-batch`).

## Install

SuCor needs Python 3.11 or newer and a C compiler, because its inner loops are a
small compiled module that is built during the install. Its dependencies are numpy,
scipy, nibabel and threadpoolctl; it needs neither PyTorch nor DIPY.

```bash
pip install "sucor @ git+https://github.com/sreekarchigurupati/sucor"
```

To run the refinement on a GPU (`--device webgpu`), install `sucor[webgpu]` in place
of `sucor`; it works with any GPU that has a Vulkan, Metal or Direct3D 12 driver. To
work from a clone with the pinned dependency versions, install
[uv](https://docs.astral.sh/uv/) and run:

```bash
git clone https://github.com/sreekarchigurupati/sucor
cd sucor
uv sync
```

Then put `uv run` in front of the commands below.

### Container

A ready image is published at `ghcr.io/sreekarchigurupati/sucor`. The same image runs
on Linux, macOS and Windows, on Intel/AMD and ARM machines.

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD":/data \
    ghcr.io/sreekarchigurupati/sucor --plus dwi_LR.nii.gz --minus dwi_RL.nii.gz
```

The container starts in `/data`, so paths are relative to the directory you mount
there. On a cluster without Docker, Apptainer runs the same image:

```bash
apptainer run docker://ghcr.io/sreekarchigurupati/sucor --plus dwi_LR.nii.gz --minus dwi_RL.nii.gz
```

The image runs on the CPU and uses the CPUs the container is allowed (`docker run
--cpus` and `--cpuset-cpus` are both respected). To use a GPU, install SuCor with pip
and pass `--device webgpu`.

## Quick start

Correct two diffusion series:

```bash
sucor --plus dwi_LR.nii.gz --minus dwi_RL.nii.gz
```

Correct a BOLD series from a spin-echo fieldmap pair:

```bash
sucor --mode fmri --plus fmap_LR.nii.gz --minus fmap_RL.nii.gz --bold task_bold.nii.gz
```

Correct a diffusion pair for susceptibility, eddy currents and motion:

```bash
sucor --plus dwi_LR.nii.gz --minus dwi_RL.nii.gz --eddy \
    --bvals-plus LR.bval --bvecs-plus LR.bvec \
    --bvals-minus RL.bval --bvecs-minus RL.bvec
```

Outputs go to `results/`: the corrected images, the displacement field in voxels,
and the Jacobian map. The PE axis is read from the BIDS JSON sidecars or,
without them, from the NIfTI headers; if neither gives it, `--pe-axis` is required.

[USAGE.md](USAGE.md) covers inputs, outputs, every option, batch runs, settings
files and the Python interface.

## How it works

The method runs in six stages. [METHOD.md](METHOD.md) describes each one in detail.

| Stage | What it does |
|---|---|
| 0. Motion | Estimates rigid head motion between the two images, together with a smooth field. |
| 1. Gain | Removes the smooth intensity difference between the two images. |
| 2. Transport | Makes a first estimate of the field, one PE line at a time, by closed-form 1-D optimal transport. |
| 3. Regularisation | Smooths that field across lines while keeping its sharp edges. |
| 4. Refinement | Adjusts the field to minimise the difference between the two corrected images. |
| 5. Correction | Applies the field to every volume with a sum-conserving resampling. |

On the CPU the output is identical, bit for bit, across repeated runs and thread
counts on one platform. A GPU result is close to the CPU result but not identical.

## Results

These are results of a population-scale evaluation against TOPUP (FSL 6.0.7.18,
`b02b0.cnf`). The paper describing the method and the full evaluation is in
preparation. They were measured with a PyTorch implementation of the same method.
The current code runs on compiled kernels and is about twice as fast on a 12-pair
check, where the two implementations agreed to within their own sensitivity to
rounding (about 1% on the difference between the two corrected images). The
evaluation has not been rerun with the current code.

- Run time. One HCP 3 T b0 pair, 20 participants, on an exclusive node (AMD EPYC
  7742). With one thread SuCor took 71.6 s and TOPUP 893 s. With eight threads
  (`topup --nthr=8`) SuCor took 30.9 s and TOPUP 281 s. These are times of a call
  after the libraries are loaded. The first `sucor()` call in a new process also
  imported parts of PyTorch and SciPy, which took about 6 s with the files cached and
  up to four minutes from a network file system that had not been read before. When
  timing or batching, make one small warm-up call first, or keep one process for many
  pairs (`sucor-batch`).
- Accuracy at 3 T (HCP, 1,065 participants, 1,047 of them with a gradient-echo
  fieldmap). The simulated displacement error was 0.33 voxels against 0.37 for TOPUP,
  and lower with SuCor in 99% of participants. Correlation with the measured fieldmap
  was 0.939 against 0.936, higher with SuCor in 80%. Edge alignment of the corrected
  b0 with the T2-weighted image was higher in 93%. The same holds in the 675
  participants who were not used to choose the constants.
- Head motion between the two images. The advantage holds up to 5 mm of motion:
  edge alignment was higher than with TOPUP in 87% of the 154 participants who moved
  more than 2 mm. Without Stage 0 the correction degrades above 1 mm and is worse
  than no correction above 5 mm.
- Where TOPUP is ahead. Agreement of the two diffusion series at 7 T (FA difference
  0.075 after TOPUP, 0.079 after SuCor). Repeatability of the field between
  acquisitions (0.53 against 0.55 mm in HCP adults, 0.40 against 0.43 mm in
  children). Agreement of fMRI reference images with the T2-weighted image, by
  margins below 0.003.
- Contribution of the stages (HCP 3 T). Stage 0 and Stage 4 set the accuracy.
  Starting Stage 4 from the Stage 2 field in place of zeros saves about a quarter of
  its iterations. Stage 3 smooths the Stage 2 field (the difference between
  neighbouring lines falls from 0.82 to 0.28 voxels) without changing the accuracy
  after Stage 4. Stage 1 improves the agreement of the two diffusion series at 7 T.

## Tests

```bash
uv run pytest
```

The tests use synthetic data and need no downloads.

## Licence

BSD 3-Clause. See [LICENSE](LICENSE).
