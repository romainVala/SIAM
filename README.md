# SIAM
<!-- ALL-CONTRIBUTORS-BADGE:START - Do not remove or modify this section -->
[![All Contributors](https://img.shields.io/badge/all_contributors-3-orange.svg?style=flat-square)](#contributors-)
<!-- ALL-CONTRIBUTORS-BADGE:END -->

SIAM : **Segment It All Model** a head segmentation model designed to be robust to contrast, resolution, and **pathology**.
Trained on **synthetic data**, it can therefore process any 3D human head volume (T1, T2, FLAIR, ... CT).
Compared to other models trained on synthetic data, we train on a small number of subjects, but with a high anatomical
quality of the input labels: we therefore aim to improve both the precision and the consistency with the image tissue contrast.

If useful, please cite (and maybe add a star here)
> Valabregue, R., Khemir, I., Bardinet, E., Rousseau, F., Auzias, G. & Dorent R. (2026).
> _SIAM : Head and Brain MRI Segmentation from Few High-Quality Templates via Synthetic Training._
> ArXiv. [https://arxiv.org/abs/2605.02737](https://arxiv.org/abs/2605.02737)

## Documentation

- [Installation](docs/installation.md) : local install with pip, Docker / Singularity, Apple Silicon, memory needs (GPU / CPU)
- [How to use it](docs/usage.md) : basic commands, model weights, specific options
- [What's new](docs/whats_new.md) : list of changes since v0.4, with dates (to decide whether to update)
- [Previous models](docs/models.md) : models 1, 2 and 3

Quick start:
```bash
pip install -e .            # from the cloned repository (installs nnU-Net >= 2.9, needed by model 4)
siam-pred -i INPUT_FILENAME -m 4
```

![SIAM model 4, Allen gray matter parcellation](docs/images/SIAM_all_label_T2_Allen.jpg)

![SIAM model 4, BrainColor (AssN) gray matter parcellation](docs/images/SIAM_all_label_T2_AssN.jpg)

## Model 4 (default, `-m 4` or `-m 0`) : from tissues to regions

**Predicted labels** (~370 labels, left / right separated, full list in
[All_lab_Allen_remaps.csv](SIAMpred/labels/All_lab_Allen_remaps.csv)):
- **The tissue task** : 8 tissues, gray matter, white matter, thalamus, deep nuclei, cerebellum, CSF, skull, head
- [Allen Human Reference Atlas - 3D (2020)](https://community.brain-map.org/t/allen-human-reference-atlas-3d-2020-new/405),
  133 of the 141 original structures : Allen gray matter parcellation, white matter and brainstem, deep nuclei,
  hippocampus (3 sub-regions) and amygdala (10 sub-regions), thalamic nuclei, ventricles. The cerebellar cortex is
  replaced by the DeepCERES lobules ; olfactory bulb, olfactory tubercle, olfactory tract, mammillothalamic tract and
  central canal of medulla oblongata have been omitted
- 2 different gray matter parcellations : Allen (53 regions per hemisphere) or BrainColor (50 regions per hemisphere,
  [DKT protocol](https://mindboggle.info/braincolor/), trained from [VolBrain-AssemblyNet](https://github.com/volBrain-net/AssemblyNet)
  labels, noted AssN), as illustrated above
- [DeepCERES](https://volbrain.net/services/DeepCERES) : cerebellum lobules
- extra-cerebral labels (skull, vertebrae, eyes, muscles, fat, skin, vessels ...) : manual segmentations, as described
  in the [paper](https://arxiv.org/abs/2605.02737), on the same data as models 2 and 3 (vessels and skull)
- one anomaly label (`-r Lesion`, optional)
- complete label list of each model, with the label values predicted by nnU-Net, in
  [SIAMpred/labels/models_labels](SIAMpred/labels/models_labels) : `tissue.json` for the tissue task and
  `reg_<region>.json` for each sub-region model (`reg_GM_Allen.json`, `reg_GM_AssN.json`, `reg_WM.json` ...)

**What's new**
- **high resolution** : the segmentation is computed at **0.5 mm** (a 1 mm `--lowres` version is also available)
- **hierarchical task** : first a tissue segmentation, then for each tissue a sub-region segmentation, constrained by
  the tissue, with a modular choice of the regions (`-r`, only those models are downloaded)
- **anomalies** : unlike model 3, the anomaly detection is now optional and separated from the tissue labeling, so one
  gets the full tissue labeling even in presence of anomalies, and the Lesion model gives the anomaly localisation

**How it works** : the tissue model is a cascade network (1 mm then 0.5 mm), followed by the sub-region models.
Trained on the same 5 subjects as model 2 (without MIDA), with the Allen labels.

See [How to use it](docs/usage.md) for all options.  
[Previous models](docs/models.md) are still available with the -m option : models 1, 2 and 3.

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
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/HughYau"><img src="https://avatars.githubusercontent.com/u/42570255?v=4?s=100" width="100px;" alt="Hugh"/><br /><sub><b>Hugh</b></sub></a><br /><a href="https://github.com/romainVala/SIAM/commits?author=HughYau" title="Code">💻</a></td>
    </tr>
  </tbody>
</table>

<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->

This project follows the [all-contributors](https://github.com/all-contributors/all-contributors) specification. Contributions of any kind are welcome!