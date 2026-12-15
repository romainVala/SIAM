# SIAM
<!-- ALL-CONTRIBUTORS-BADGE:START - Do not remove or modify this section -->
[![All Contributors](https://img.shields.io/badge/all_contributors-2-orange.svg?style=flat-square)](#contributors-)
<!-- ALL-CONTRIBUTORS-BADGE:END -->

> **NEW version: model 4** (`-m 4`, now the default) : whole head segmentation in ~370 labels at 0.5 mm, from tissues to
> brain regions (cortical parcellations, white matter, deep nuclei, thalamus, cerebellum), skull, head and lesions.
> See [How to use it](docs/usage.md).

SIAM : **Segment It All Model** a head segmentation model designed to be robust to contrast, resolution, and **pathology**.
Trained on synthetic data, it can therefore process any 3D human head volume (T1, T2, FLAIR, etc., and even CT).

## Model 4 (default, `-m 4` or `-m 0`) : from tissues to regions

**Predicted labels** (left / right separated, full list in [All_lab_Allen_remaps.csv](SIAMpred/labels/All_lab_Allen_remaps.csv)):
- 8 tissues : gray matter, white matter, thalamus, deep nuclei, cerebellum, CSF, skull, head
- gray matter : two cortical parcellations to choose from, Allen (53 regions per hemisphere) or
  DKT / BrainColor (50 regions per hemisphere)
- white matter and brainstem (corpus callosum, fornix, peduncles, pons, medulla ...), thalamic and hypothalamic
  nuclei, deep nuclei (caudate, putamen, pallidum, claustrum, amygdala, hippocampus, substantia nigra, red nucleus,
  subthalamic nucleus ...), cerebellum lobules and nuclei, ventricles and choroid plexus
- extra-cerebral : skull (with diploe), vertebrae, maxilla, nasal cavity, ears, eyes, optic nerves, muscles, fat,
  skin, vessels, dura, pituitary gland
- anomalies (`-r Lesion`, optional) : one anomaly label, for the anomaly localisation (see below)

**Strengths**
- **high resolution** : the segmentation is computed at **0.5 mm** (a 1 mm `--lowres` version is also available)
- robust to contrast, resolution and pathology : any MRI contrast or CT, no need for a T1
- whole head, not only the brain
- modular : choose the regions you need with `-r`, only those models are downloaded
- anomalies : unlike model 3, the anomaly detection is now optional and separated from the tissue labeling, so one
  gets the full tissue labeling even in presence of anomalies, and the Lesion model gives the anomaly localisation

See [How to use it](docs/usage.md) for the options (`-r`, `--lowres`, `--regroup_regions`, `--slicer_scene` ...),
and [More details and previous models](docs/models.md) (training of model 4, models 1, 2 and 3).

If useful, please cite (and maybe add a star here)
> Valabregue, R., Khemir, I., Bardinet, E., Rousseau, F., Auzias, G. & Dorent R. (2026).
> _SIAM : Head and Brain MRI Segmentation from Few High-Quality Templates via Synthetic Training._
> ArXiv. [https://arxiv.org/abs/2605.02737](https://arxiv.org/abs/2605.02737)

![SIAM](https://github.com/user-attachments/assets/ef94239e-60fe-463c-94f3-88b85fced7d4)

## Documentation

- [Installation](docs/installation.md) : local install with pip, Docker / Singularity, Apple Silicon, memory needs (GPU / CPU)
- [How to use it](docs/usage.md) : basic commands, model weights, specific options
- [More details and previous models](docs/models.md) : model 4 training, models 1, 2 and 3

Quick start:
```bash
pip install -e .            # from the cloned repository (installs nnU-Net >= 2.9, needed by model 4)
siam-pred -i INPUT_FILENAME -m 4
```

## Thanks
We thank the [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) team for providing the training framework,
and we built this inference tool based on [HD-BET](https://github.com/MIC-DKFZ/HD-BET).

We thank B. Billot and E. Iglesias for their original [SynthSeg](https://github.com/BBillot/SynthSeg) method:
training on synthetic data enables robust, contrast-agnostic segmentation models.
It is worth the try, and we are still working to improve it, adding more tissues and robustness to anomalies.

Thanks to Fernando and the [torchio](https://github.com/TorchIO-project/torchio) library! My favorite 3D augmentation tool, which we used to build the generative model.


## Contributors ✨

Thanks goes to these wonderful people ([emoji key](https://allcontributors.org/docs/en/emoji-key)):

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<table>
  <tbody>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://www.linkedin.com/in/benoit-beranger/"><img src="https://avatars.githubusercontent.com/u/16976839?v=4?s=100" width="100px;" alt="Benoît Béranger"/><br /><sub><b>Benoît Béranger</b></sub></a><br /><a href="https://github.com/romainVala/SIAM/commits?author=benoitberanger" title="Code">💻</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://scholar.google.com/citations?user=00jLGq8AAAAJ&hl=en"><img src="https://avatars.githubusercontent.com/u/8930807?v=4?s=100" width="100px;" alt="Chris Rorden"/><br /><sub><b>Chris Rorden</b></sub></a><br /><a href="https://github.com/romainVala/SIAM/commits?author=neurolabusc" title="Code">💻</a></td>
    </tr>
  </tbody>
</table>

<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->

This project follows the [all-contributors](https://github.com/all-contributors/all-contributors) specification. Contributions of any kind are welcome!