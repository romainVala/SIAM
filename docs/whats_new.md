# What's new

Changes that matter for users, dated by their arrival on the main branch, to help you decide whether to update
(`git pull`). See the pull requests for the technical details.

## Current release : v0.4 (2026-12-15)

- Model 4 (default): high resolution output (0.5 mm), hierarchical prediction from tissues to sub-regions, anomalies.
  See the [README](../README.md) and the [release notes](https://github.com/romainVala/SIAM/releases/tag/v0.4).
- Install this version: `pip install "git+https://github.com/romainVala/SIAM@v0.4"`
- **Docker images** [`romainvalabregue/siam`](https://hub.docker.com/r/romainvalabregue/siam) (tags `gpu` = `latest`,
  `cpu`, `v0.4-gpu`, `v0.4-cpu`): built on **2026-12-15** from v0.4. They do **not** contain the changes listed below.
  The Docker images are updated only for important changes; to get the latest changes with Docker, build the image
  from the repository (see [Installation](installation.md#docker-or-singularity)).

## Changes on the main branch since v0.4 (not in a release nor in the Docker images)

### 2026-12-17 : faster resampling of the input image (#56)

- **Faster**, mainly when sub-regions are segmented (`-r ...`): the input image is resampled to 0.5 mm for the second
  stage of the tissue model and again for each 0.5 mm region model. Measured by the author (RTX 5080, 4 CPU cores):
  1 mm T1 with 5 region models, 267 s → 206 s; 0.7 mm input, 184 s → 142 s; tissue model alone, 97 s → 92 s.
  Strongly anisotropic inputs (e.g. 0.7 × 0.7 × 4.9 mm) gain less (169 s → 153 s).
- **Same segmentations**: output labels identical voxel by voxel.

### 2026-12-17 : faster tissue model for 1 mm inputs (#54)

- **Faster** for 1 mm inputs: between the two stages of the tissue model, the first stage labels are resampled from
  1 mm to 0.5 mm about 10 times faster (about 40 s saved per subject, more on slower CPUs).
  Measured by the author: `-m 4 --HR`, 1 mm T1, about 165 s → 125 s per subject. Other resolutions: no change.
- **Less memory** during this step (peak about halved).
- **Same segmentations**: output labels identical voxel by voxel.

### Should you update?

- Yes if you process many subjects, especially at 1 mm or with sub-regions: same results, shorter runs.
- No new option, no change of the outputs or of the model weights: updating is optional.
- Installed with `pip install -e .` (editable): `git pull` is enough. Other installs: `git pull`, then
  `pip install .` again. Docker / Singularity: keep the v0.4 image, or build your own from the repository.
