[← back to the README](../README.md)

# More details and previous models

## Model 4 : technical details

The task is hierarchical : first a tissue segmentation, then for each tissue a sub-region segmentation, constrained by
the tissue. The tissue model is a cascade network (1 mm then 0.5 mm), followed by the sub-region models.
- gray matter, white matter and deep nuclei sub-regions are trained from the Allen Brain atlas
  ([Allen Human Reference Atlas - 3D](https://community.brain-map.org/t/allen-human-reference-atlas-3d-2020-new/405))
- the second gray matter parcellation, noted AssN, follows the [BrainColor](https://mindboggle.info/braincolor/)
  protocol (DKT, Desikan-Killiany-Tourville), trained from [VolBrain-AssemblyNet](https://github.com/volBrain-net/AssemblyNet) labels
- cerebellum sub-regions are trained from [DeepCERES](https://volbrain.net/services/DeepCERES)

## Previous models

- **Model 3** (`-m 3`) extends SIAM v2 robustness toward anatomical **anomalies**, which are segmented as an extra [label](../labels.json).
  Tissue segmentation at 0.75 mm.
- **Model 2** (`-m 2`) has been well evaluated on healthy subjects ([paper](https://arxiv.org/abs/2605.02737)). Trained
  from 6 high-quality templates, it shows great performance on healthy brains for tissue segmentation
  (12 brain tissues + head\/skull\/dura mater\/vessel), at 0.75 mm.
- **Model 1** (`-m 1`) performs a 39-region segmentation task, as illustrated in the figure of the [README](../README.md). It is an old version
  trained on 3 subjects, a first attempt at extra-cerebral [labels](../labels.json) (use `-m 4` instead).
