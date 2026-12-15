[← back to the README](../README.md)

# Previous models

- **Model 3** (`-m 3`) extends SIAM v2 robustness toward anatomical **anomalies**, which are segmented as an extra [label](../labels.json).
  Tissue segmentation at 0.75 mm.
- **Model 2** (`-m 2`) has been well evaluated on healthy subjects ([paper](https://arxiv.org/abs/2605.02737)). Trained
  from 6 high-quality templates, it shows great performance on healthy brains for tissue segmentation
  (12 brain tissues + head\/skull\/dura mater\/vessel), at 0.75 mm.
- **Model 1** (`-m 1`) performs a 39-region segmentation task, as illustrated in the figure below. It is an old version
  trained on 3 subjects, a first attempt at extra-cerebral [labels](../labels.json) (use `-m 4` instead).

![SIAM](https://github.com/user-attachments/assets/ef94239e-60fe-463c-94f3-88b85fced7d4)
