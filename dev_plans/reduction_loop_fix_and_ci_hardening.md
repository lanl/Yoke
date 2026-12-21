# Plan: reduction-module infinite loop, and GitHub CI hardening

Branch: `model_bugfix_test_hardening`.

## 1. `CNN_Reduction_Module` can loop forever

### Problem

`CNN_Reduction_Module.__init__` (`src/yoke/models/CNNmodules.py`, the
`while W > W_lim or H > H_lim` loop) keeps adding stride-2 convolutions until
the feature map is at or below `size_threshold`.

Once one axis is at or below its limit, that axis gets stride 1 with padding
`2 * stride = 2`. For a kernel of size k, the output along that axis is
`n + 4 - k + 1`, which **grows by 2 when k = 3**. The two axes can then
alternate forever, for example (8, 10) -> (10, 8) -> (8, 10), with a new layer
appended on every pass, so memory grows until the process is killed.

The models that use kernel 3 by default (`gaussian_policyCNN`,
`hybrid2vectorCNN`, `Image2VectorCNN`) are affected. This surfaced while
shrinking the test image sizes: `(1, 128, 64)` hung the policy CNN tests.

### Findings (replaying the size arithmetic with `conv2d_shape`, no layers built)

- **The harness configurations terminate today.** `ch_lsc_policy`,
  `ch_lsc_reward` and `ch_lsc_inverse` (1120x800, kernel 3, thresholds 16x16
  and 12x12) all finish, in 7-8 layers.
- **A sweep of 12,936 configurations** (kernels 3, 5 and 7; four thresholds;
  H in 16-1800; W in 16-900): **578 never terminate** today, all of them with
  kernel 3.
- **Changing the stride-1 padding to `(k - 1) // 2`** (size-preserving)
  removes all 578 hangs, **but changes the final feature-map shape for 6,162
  configurations that terminate today**. That changes the input size of the
  following linear layer, so checkpoints trained with those configurations
  would no longer load.

### Fix (decided 2026-12-21: fix the root cause, accept the architecture change)

- **Stride-1 axes get size-preserving padding.** When an axis is already at or
  below its limit, its padding becomes `(kernel - 1) // 2` instead of
  `2 * stride`. With an odd kernel the axis then keeps its size, so it can't
  grow back above the limit, and the loop always terminates. The stride-2
  padding is unchanged.
- **A safety net stays in the loop:** a repeated `(H, W)` state, or an
  iteration cap, raises a `ValueError` naming the image size, kernel, stride
  and threshold, so no future change can bring back a silent infinite loop.
- **The compatibility cost is accepted.** About half of the kernel-3
  configurations that terminate today get a different final shape, and their
  checkpoints won't load. The three LSC harness configurations are
  **unchanged** (checked against the real modules: 15x13 at depth 7 for policy
  and reward, 11x10 at depth 8 for inverse, before and after), and their few
  old checkpoints were stale anyway.

### Tests (`tests/models/test_cnn_module.py`)

- **Sizes that used to loop now build:** for example `(1, 128, 64)` and
  `(1, 256, 128)` with kernel 3. The final map is at or below the threshold,
  and stride-1 axes keep their size.
- **A sweep test:** over a grid of sizes, kernels 3, 5 and 7, and several
  thresholds, construction always terminates within the threshold.
- **Pinned shapes:** the final shapes and layer counts of the three harness
  configurations and the defaults are pinned at their new values.
- **The safety net:** a configuration that can't shrink (for example a kernel
  of 1, if it cycles) raises `ValueError` instead of hanging.
- The `TEST_IMG_SIZE` comments in the test files are updated, since the size
  no longer has to avoid the bug.

## 2. GitHub CI hardening (`.github/workflows/`)

The `Build, test, lint` job usually takes 4-5 minutes, but twice
(2026-11-25 and 2026-12-15) it starved for 47-51 minutes and lost the runner.
The test-size reductions already merged (peak memory 19.9 GB to 1.7 GB)
remove the main cause. To harden further:

- **Thread caps,** as in `.gitlab-ci.yml`: `OMP_NUM_THREADS`,
  `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` set to 4, at job level.
- **`timeout-minutes: 30`** on `build-linux`, and **`timeout-minutes: 20`**
  on the docs job. A runner that starves then fails in a bounded time,
  instead of hanging for nearly an hour.
- **CPU-only PyTorch first (decided):** install `torch`, `torchvision` and
  `torchaudio` from the PyTorch CPU index before `flit install --deps=all`, as
  GitLab CI does. That avoids downloading the multi-GB CUDA builds on every
  run. The docs job (`docbuild.yml`) gets the same step before its flit
  install (decided 2026-12-21).

## Verification

- `pytest -Werror` for the full suite in `.venv` (Python 3.11): 933 or more
  tests pass. The new tests fail on the old code: the cycle test hangs, so
  it runs under a timeout.
- Ruff `check`, `--preview` and `format --check` on the changed paths.
  `tests` and `src/yoke/models` are strict lint paths in CI.
- The YAML of the workflows parses. GitHub validates it when the PR runs.

## Decisions (2026-12-21)

- Install CPU-only PyTorch in the GitHub test job before the flit install.
- Fix the root cause of the reduction loop. Backward compatibility of
  checkpoints is not preserved.
