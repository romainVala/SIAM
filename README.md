# SIAM
<!-- ALL-CONTRIBUTORS-BADGE:START - Do not remove or modify this section -->
[![All Contributors](https://img.shields.io/badge/all_contributors-2-orange.svg?style=flat-square)](#contributors-)
<!-- ALL-CONTRIBUTORS-BADGE:END -->

> **SIAM v4 is there** (`-m 4`): tissue segmentation at 0.5 mm plus sub-region models (GM parcellations, WM, deep nuclei, thalamus, head, skull, lesion ...).
> It is available now and will soon become the default model. See [How to use it](docs/usage.md).

SIAM : **Segment It All Model** a head tissue segmentation model designed to be robust to contrast, resolution, and **pathology**.
Trained on synthetic data, it can therefore process any 3D human head volume (T1, T2, FLAIR, etc., and even CT).

The current version performs **tissue segmentation**, at 0.75 mm

- **Model 1** (-m 1) performs a 39-region segmentation task, as illustrated in the figure. It is an old version trained on 3 subjects, a first attempt at extra-cerebral [labels](labels.json) (use -m 4 instead) 

- **Model 2** (-m 2) has been well evaluated on healthy subjects [here](https://arxiv.org/abs/2605.02737), trained from 6 high-quality templates it shows great performance in healthy brain for tissue segmentation (12 brain tissues + head\/skull\/dura mater\/vessel)

- **Model 3** (-m 3), extends siam's v2 robustness toward anatomical **anomalies**, which are segmented as an extra [Label](labels.json).  

- **Model 4** (default, -m 4 or -m 0) - Allen region model - "From tissue to Regions" proposes a hierarchical task, first a tissue segmentation, then for each tissue a subregion segmentation, constrained by the tissue.  
The tissue model is now working at **0.5 mm** with a cascade network (1 mm then 0.5 mm) followed by constrained sub-region models.  
Gray matter, white matter and deep nuclei subregions are trained from the Allen Brain atlas ( [Allen Human Reference Atlas - 3D](https://community.brain-map.org/t/allen-human-reference-atlas-3d-2020-new/405) )  
For Gray matter, a second parcellation (AssN) is proposed : [BrainColor](https://mindboggle.info/braincolor/) (DKT Desikan-Killiany-Tourville protocol), noted here AssN as we trained from [VolBrain-AssemblyNet](https://github.com/volBrain-net/AssemblyNet) labels  
Cerebellum subregions are trained from [DeepCERES](https://volbrain.net/services/DeepCERES)
[How to use it](docs/usage.md). 
  

If useful, please cite (and maybe add a star here)
> Valabregue, R., Khemir, I., Bardinet, E., Rousseau, F., Auzias, G. & Dorent R. (2026).
> _SIAM : Head and Brain MRI Segmentation from Few High-Quality Templates via Synthetic Training._
> ArXiv. [https://arxiv.org/abs/2605.02737](https://arxiv.org/abs/2605.02737)

![SIAM](https://github.com/user-attachments/assets/ef94239e-60fe-463c-94f3-88b85fced7d4)

## Documentation

- [Installation](docs/installation.md) : local install with pip, Docker / Singularity, Apple Silicon, memory needs (GPU / CPU)
- [How to use it](docs/usage.md) : basic commands, model weights, specific options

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