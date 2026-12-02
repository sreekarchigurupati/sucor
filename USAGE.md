# Using SuCor

SuCor corrects susceptibility (B0) distortion in opposite phase-encoding (PE) EPI
pairs. It estimates one scalar PE-axis displacement field from a blip-up/blip-down
b0 pair, then applies a mass-conserving CDF pullback to warp the data back into
place. It works on diffusion (dMRI) and functional (fMRI) data, and can optionally
run eddy-current + motion correction composed with the susceptibility field in a
single resampling.

The correction algorithm is in `sucor.py`; `sucor_eddy.py` is the eddy-current and
motion correction behind `--eddy`; `sucor_batch.py` schedules independent pairs
without changing either. The method is described in `METHOD.md`.

## Install

Requires Python ≥ 3.11. Deps are numpy, scipy, torch, nibabel and threadpoolctl.
Eddy-current and motion correction (`--eddy`) registers each volume with DIPY:
install the `dipy` extra for it (`pip install .[dipy]`). The distortion correction
itself does not need DIPY; the motion between the two arms (Stage 0) is estimated
inside the correction.

With pip, in a Python ≥ 3.11 environment:

```bash
pip install "sucor[dipy] @ git+https://github.com/sreekarchigurupati/sucor"
```

From a clone, with uv and the pinned `uv.lock`:

```bash
uv sync          # creates the venv and installs deps
```

Then prefix the commands below with `uv run`, or activate the venv. `README.md`
shows how to run the container image.

## Which command for which data

| You have | Run | You get |
|---|---|---|
| Two diffusion series with opposite PE | [the basic case](#diffusion-the-basic-case) | both series corrected, every volume |
| One diffusion series and a single b0 with the opposite PE | the same command; give the b0 as the other input | the series and the b0 corrected |
| Only a b0 pair | the same command | the two b0 images corrected, and the field |
| Two diffusion series, and you also want eddy-current and motion correction | [`--eddy`](#diffusion-with-eddy-and-motion-correction) | both series corrected for all three, on one grid |
| A spin-echo fieldmap pair and a BOLD series | [`--mode fmri`](#functional) | the BOLD series corrected |
| The same, where the fieldmap and the BOLD have different readout times | [readout options](#different-readout-times-between-estimate-and-apply) | the field rescaled before it is applied |
| Many subjects | [`sucor-batch`](#correcting-a-cohort-in-parallel) | one output directory per pair |

## Inputs

- `--plus` / `--minus`: the two images with opposite PE directions, PE+ (blip-up) and
  PE- (blip-down), whichever direction your PE axis has (LR/RL, AP/PA, ...). In dMRI
  these are the diffusion series (or a series and a b0, or two b0 images); in fMRI
  they are the spin-echo fieldmap pair. The examples below use an LR/RL pair.
- Which of the two you call plus does not change the correction. The field and the
  Jacobian are on the grid of the `--plus` image, and `--bold-pe` and the
  `--bvals-`/`--bvecs-` options have to follow the same choice.
- The field is estimated from the first volume of each input, so in dMRI that volume
  has to be a b0. (From Python, `b0_index` picks another volume; with `--eddy` the
  mean of all b0 volumes is used.)
- `--pe-axis` is the array axis of the NIfTI that is the PE axis: 0, 1 or 2. For a
  typical axial acquisition LR/RL is 0 and AP/PA is 1. If you leave it out, it is
  read from `PhaseEncodingDirection` in the BIDS JSON sidecar next to either input
  (`dwi_LR.json` for `dwi_LR.nii.gz`; `i`, `j`, `k` are 0, 1, 2). Without a sidecar
  it is 0, and a warning says so. An option you give always wins: if `--pe-axis`
  or `--bold-pe` contradicts a sidecar, the run prints a warning and uses your
  value, since headers can be wrong. The run stops only when the two sidecars
  contradict each other and you gave no `--pe-axis` to settle it.
- In fMRI, `--bold-pe` is found the same way: the BOLD sidecar's direction is
  compared with those of the pair. Without sidecars it is `plus`.
- There is no detection from the images themselves. Without sidecars, give
  `--pe-axis`.
- The two inputs must have the same grid (shape and voxel size), and in fMRI the
  BOLD series must be on the grid of the fieldmap pair. Voxel sizes are read from the
  NIfTI header.

## Outputs

Written to `--out-dir` (default `results/`) as float32 NIfTI. Each output is named
after its input file, followed by what it is. For
`--plus dwi_LR.nii.gz --minus dwi_RL.nii.gz`:

- `dwi_LR_corrected.nii.gz`, `dwi_RL_corrected.nii.gz`: the two inputs corrected, every
  volume, kept separate. The Jacobian gives the per-voxel conditioning of each side
  (PE+ is `J`, PE- is `2 − J`).
- `<bold>_corrected.nii.gz`: the corrected BOLD series (fMRI), named after the `--bold`
  file. In fMRI the fieldmap pair itself is not written.
- `dwi_LR_field.nii.gz`: the displacement field (voxels, along PE). The field and the
  Jacobian are on the grid of the `--plus` image and take its name.
- `dwi_LR_jacobian.nii.gz`: `1 + ∂u/∂x_PE`; values ≤ 0 mark folding.

Each corrected image stays on the grid of its own acquisition. If the head moved
between the two acquisitions (Stage 0 found motion), the corrected PE- image is
therefore not aligned voxel by voxel with the PE+ image, and the two have to be
registered before they are combined. The command line does not write that
transform. From Python it is `info_out["minus_affine"]`, and
`sucor.minus_to_plus(...)` applies it. The `--eddy` outputs are both on the PE+ grid.

`--prefix P` replaces the input names: the files are then `P_plus_corrected.nii.gz`,
`P_minus_corrected.nii.gz`, `P_bold_corrected.nii.gz`, `P_field.nii.gz` and
`P_jacobian.nii.gz`. It is required when two inputs have the same file name (for
example `AP/dwi.nii.gz` and `PA/dwi.nii.gz`), since their outputs would otherwise
overwrite each other.

## Examples

### Diffusion, the basic case

```bash
sucor --plus dwi_LR.nii.gz --minus dwi_RL.nii.gz
```

The same command covers a series with a single reverse b0
(`--plus dwi_AP.nii.gz --minus b0_PA.nii.gz --pe-axis 1`) and a b0 pair. Every volume
of each input is corrected with the one field.

### Non-default PE axis and a GPU

```bash
sucor --plus dwi_LR.nii.gz --minus dwi_RL.nii.gz \
    --pe-axis 1 --device cuda
```

### Diffusion with eddy and motion correction

This needs two full diffusion series, bvals/bvecs for each, and the `dipy` extra.
With `--eddy` the `_corrected` files are the corrected mean b0 of each series, and
the series themselves are in the eddy outputs. It writes
`dwi_LR_eddy_corrected.nii.gz` and `dwi_RL_eddy_corrected.nii.gz`, both on the PE+
grid, and the rotated b-vectors `dwi_LR_eddy_rotated_bvecs` and
`dwi_RL_eddy_rotated_bvecs`:

```bash
sucor --plus dwi_LR.nii.gz --minus dwi_RL.nii.gz --eddy \
    --bvals-plus LR.bval --bvecs-plus LR.bvec \
    --bvals-minus RL.bval --bvecs-minus RL.bvec
```

The method is data-driven (`sucor_eddy.py`): each volume is
registered to a Gaussian-process prediction of itself from the other volumes (rigid
motion plus a low-order eddy field along PE), the corrections are applied together
with the susceptibility field in one resampling, and the loop runs twice
(`--eddy-iters`). With `--eddy` the susceptibility field is estimated from each arm's
mean b0, and the PE- series is moved onto the PE+ grid by the Stage 0 motion before its
eddy correction.

### Functional

Estimate the field from a spin-echo fieldmap pair and apply it to a
single-PE BOLD series. Give `--bold-pe minus` if the BOLD was acquired in the
PE- direction and there are no JSON sidecars to read that from:

```bash
sucor --mode fmri \
    --plus fmap_LR.nii.gz --minus fmap_RL.nii.gz \
    --bold task_bold.nii.gz --bold-pe plus
```

The BOLD series is resampled without the Jacobian factor, because gradient-echo
signal is not conserved under the distortion (T2* dephasing within a voxel). The
diffusion and fieldmap images, which are spin-echo, keep it. For a spin-echo BOLD
series add `--bold-jacobian`.

### Different readout times between estimate and apply

The field scales linearly
with EPI `TotalReadoutTime`. If the pair you estimate from and the data you apply
to have different readouts, SuCor rescales automatically from co-located BIDS JSON
sidecars (e.g. `dwi_LR.json`), or you can pass them explicitly:

```bash
sucor --mode fmri --plus fmap_LR.nii.gz --minus fmap_RL.nii.gz \
    --bold task_bold.nii.gz \
    --readout-estimate 0.0342 --readout-apply 0.0581
```

Supply neither (and have no sidecars) to skip rescaling. Supplying one side but
not the other is an error, since no ratio can be formed.

## Correcting a cohort in parallel

Use `sucor-batch` for independent pairs, rather than assigning every core
to one pair. Create a JSONL manifest (one job per line, paths relative to the
manifest directory):

```jsonl
{"plus":"sub-01/LR.nii.gz","minus":"sub-01/RL.nii.gz","out_dir":"corrected/sub-01"}
{"plus":"sub-02/LR.nii.gz","minus":"sub-02/RL.nii.gz","out_dir":"corrected/sub-02"}
```

```bash
sucor-batch pairs.jsonl
```

The scheduler budgets installed RAM, not currently free RAM. On a Mac,
inactive applications may release or compress memory; for example, to choose
two concurrent jobs with four threads each:

```bash
sucor-batch pairs.jsonl --jobs 2 --threads-per-job 4
```

Automatic and explicit scheduling both reserve 1 GiB for the system and
reject a configuration whose estimated peak working set exceeds the smaller
of physical RAM, the job/container memory allocation, and any `--memory-gb`
limit. Jobs times threads per job must also fit the CPU allocation. This is
an estimate: other applications, swapping and memory pressure can still slow
or interrupt a run.

Each job invokes the unchanged single-pair CLI in a separate process and
publishes its output directory only after success. Existing output directories
and duplicate destinations are rejected. Optional `args` supplies other
single-pair flags, for example `["--mode","fmri","--bold","sub-01/bold.nii.gz"]`
or `["--pe-axis","1"]`. Do not put `--plus`, `--minus`, `--out-dir`,
`--n-cpus` or `--device` in `args`; the scheduler controls those.

The scheduler detects the CPU allocation (including affinity and container
limits) and total physical memory (capped by SLURM and cgroup allocations),
estimates the working set from the input NIfTI headers, reserves memory for
the system, and divides cores among concurrent processes. It caps a single
process at eight threads because more threads did not reduce per-pair latency
in the tested Mac workload. This is a conservative heuristic for throughput. `--max-jobs` caps the
automatically selected number of simultaneous pairs; `--jobs` instead sets
that number explicitly, subject to CPU and RAM limits. `--threads-per-job`
sets per-pair CPU threads; if omitted, allocated CPUs are divided between
jobs, with an eight-thread automatic cap. `--cpus` lowers the CPU budget,
and `--memory-gb` lowers the RAM budget for both automatic and explicit jobs.
`--jobs` and `--max-jobs` cannot be combined. Parallelism changes throughput
across pairs, not the correction algorithm; test output-array byte equality
for your own platform before relying on it.

## Useful knobs

| Flag | Default | What it does |
|------|---------|--------------|
| `--tau-charb` | 1.5 | Charbonnier edge knee, in units of cross-PE column noise. Lower = sharper/noisier field, higher = smoother. |
| `--no-align-arms` | off | Skip Stage 0, the inter-arm rigid alignment. Stage 0 removes head motion between the two PE acquisitions; because susceptibility displacement is odd under a PE flip and motion is even, the shared-field model cannot represent motion and the transport step would otherwise read it as spurious field. The motion is estimated together with a smooth field; a pair that did not move is left as it is. |
| `--no-gain` | off | Skip Stage 1, which removes the smooth intensity difference between the two images before the field is estimated. |
| `--no-refine` | off | Skip the fluid CDF-SSD refinement stage (faster; the field then relies on Stages 2 and 3 alone). |
| `--denoise-every` | 10 | Apply the edge-aware field denoise every N fluid steps; smaller = smoother. |
| `--eddy-iters` | 2 | With `--eddy`: outer iterations of the eddy and motion correction. |
| `--device` | cpu | `cpu`, `cuda`, `mps` or `auto` (CUDA if present, else Apple MPS, else the CPU). On the CPU the result does not depend on the thread count; a GPU result agrees with the CPU one to a few hundredths of a voxel, not bit for bit. |
| `--n-cpus` | all available | CPUs for the parallel steps (eddy/motion workers, 4-D field application). The default is what this process is allowed to use, not the machine's core count: it respects SLURM allocations, `taskset`, and container limits (`docker --cpus` / `--cpuset-cpus`). Also settable with the `SUCOR_N_CPUS` environment variable. Results do not depend on this value, only runtime. |
| `--bold-jacobian` | off | fMRI: keep the Jacobian factor when the BOLD series is resampled (for spin-echo BOLD). |
| `--out-dir` | results | Output directory. |
| `--prefix` | input file names | Start of the output file names (see Outputs). |

## Settings from a file

Every option of the command and every constant of the method can be set in one TOML or JSON file:

```bash
sucor --plus LR.nii.gz --minus RL.nii.gz --config settings.toml
sucor --print-config > settings.json     # everything in force, as a valid file
```

```toml
[options]                 # command-line options, long name with underscores
tau_charb = 2.0
no_gain = true
device = "auto"

[constants]               # module constants of sucor.py
STAGE4_MOMENTUM = 0.9
STAGE4_PATIENCE = 20
STAGE4_PE_SIGMA_MIN = 1.0
FLUID_SCHEDULE = [        # subsamp, fwhm_mm, n_steps, sigma_cross, sigma_pe, max_step
  [2, 4.0,  60, 3.0, 1.0, 0.4],
  [2, 2.0,  60, 2.0, 0.8, 0.3],
  [1, 1.0, 100, 1.5, 0.5, 0.2],
  [1, 0.0, 120, 1.0, 0.3, 0.15],
]

[tune]                    # the TUNE dict (Stages 1-4)
pm_tau = 1.5
s3_artur = 5
```

All three sections are optional, and a file needs only the values it changes. An option given on the command line wins over the file. Unknown names and wrong types are refused before anything runs. From Python, `sucor.set_config("settings.toml")` (or a dict) does the same for every later `sucor()` call and for the workers of `sucor_batch`; `sucor.get_config()` returns the values in force. The released defaults are the only validated setting.

## Using it as a library

The pipeline is also callable directly: `sucor(img_plus, img_minus, pe_axis=...)`
returns `(corrected_plus, corrected_minus, field, jacobian)` as numpy arrays.
See the docstring on `sucor()` in `sucor.py` for the full parameter list.

### Threads, and other libraries in the same process

`sucor()` uses the CPUs the process may use (`--n-cpus`, `SUCOR_N_CPUS`, or
`sucor.configure_threads(n)`); the result does not depend on the count. The threads are
SuCor's own: during a call torch's own threading is off, and it is restored afterwards.

On macOS, torch and some other packages (DIPY, scikit-learn) each load their own copy
of the OpenMP runtime, and only the copy loaded first can run more than one thread.
SuCor is not affected, because it does not use torch's threads. Your own code in the
same process is: if DIPY was imported first, call `torch.set_num_threads(1)` before
multi-threaded torch code of your own (or import `torch` first); if `torch` was
imported first, pass `num_threads=1` to DIPY's OpenMP functions. Otherwise the first
case crashes and the second hangs.

## Eddy and motion correction from Python

`sucor_eddy.eddy_correct_pair(...)` is what `--eddy` runs on the two series;
`sucor_eddy.eddy_correct_series(...)` corrects one series given its field.
