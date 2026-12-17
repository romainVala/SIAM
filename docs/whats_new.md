# What's new

Changes that matter for users, newest first, dated by their arrival on the main branch. The goal is to help you decide whether to update (`git pull`); see the
pull requests for the technical details.

## Since v0.4 (main branch, not released yet)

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
  `pip install .` again. Docker / Singularity: rebuild the image.

## v0.4 (2026-12-15)

Model 4 (default): high resolution output (0.5 mm), hierarchical prediction from tissues to sub-regions, anomalies.
See the [README](../README.md).
