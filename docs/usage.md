[← back to the README](../README.md)

# How to use it

## Quick usage

```bash
siam-pred -i INPUT_FILENAME 
```

INPUT_FILENAME must be a nifti file containing 3D volume data. 4D image sequences are not supported.


```bash
siam-pred -i INPUT_FOLDER -o OUTPUT_PREFIX -m 4
```

The above command will look for all nifti files in the INPUT_FOLDER
and save the predictions in a sub-folder containing the OUTPUT_PREFIX name.
If `-o` is not specified, the results are stored in the same folder, with a prefix.
If `-o` is an absolute path (ex: `-o /data/siam_out`), it is used as the output folder (created if needed)
and the output files keep the default model prefix.
`-m` model number (default 4, `-m 0` is the same ; possible values 1, 2, 3, 4)

Already existing outputs are not recomputed: a model is skipped when all its outputs exist,
so a command can be rerun safely, for instance to add a region or to only regroup the labels.

## All usage

Output of `siam-pred -h`:

```
usage: siam-pred [-h] -i INPUT [-o OUTPUT] [-device DEVICE] [--verbose] [-m MODEL] [-n NB_FOLD] [-r REGION] [--lowres]
                 [--fast] [--save_proba] [--regroup_regions] [--slicer_scene] [--zoom ZOOM] [--zoom_highres_only]
                 [-nbworker NBWORKER] [--HR]

options:
  -h, --help            show this help message and exit
  -i, --input INPUT     input. Can be either a single file name or an input folder. If file: must be nifti (.nii.gz)
                        and can only be 3D. No support for 4d images, use fslsplit to split 4d sequences into 3d
                        images. If folder: all files ending with .nii.gz within that folder will be segmented.
  -o, --output OUTPUT   Optional. A relative string is added to the output prefix (outputs in <input
                        folder>/<prefix><string>). An absolute path is used as the output folder (default prefix
                        kept).
  -device DEVICE        used to set on which device the prediction will run. Can be 'cuda' (=GPU), 'cpu' or 'mps'.
                        Default: cuda
  --verbose             Talk to me.
  -m, --model MODEL     Optional: model number : 4 (default, 0 is the same), 1, 2 or 3. Model 4 needs nnU-Net >= 2.9
                        (.safetensors weights), see docs/installation.md
  -n, --nb_fold NB_FOLD
                        Optional: only the first N folds of each model are used (and downloaded). Use 1 for a quick
                        prediction. Default is 0 : all the folds
  -r, --region REGION   Optional (model 4): comma separated list of the region models to run (only those are
                        downloaded), ex: -r CSF,GM_allen,WM available:
                        CSF,GM_AssN,GM_allen,WM,Cereb,deep_nuclei,Thal,Head,Skull,Lesion default is all, use -r none
                        for the tissue only. An unknown name prints the list of the available regions (note the Lesion
                        region, to add Lesion detection)
  --lowres              model 4 only : skip the second (0.5mm) cascade stage : the tissue is predicted at 1mm by the
                        low res model only, and the region models (-r, default all) use this 1mm tissue segmentation,
                        with the 1mm version of the region models when it exists (CSF, Head, deep_nuclei ; Lesion
                        still runs at 0.5mm). Faster. '_res1mm_' is added to the output prefix (ex: siamV04_res1mm_*,
                        or with -o test : siamV04test_res1mm_*), so that the default and the --lowres predictions
                        never share a file. --lowres -r none : tissue only, with -n 1 this is a very light version
                        (ex: for a brain mask)
  --fast                faster prediction of the second (0.5mm) cascade stage and of the region models (not Lesion) :
                        the tiles overlap as little as possible instead of by one half (most voxels are predicted once
                        per fold instead of up to 8 times), and for the cascade they cover the head only instead of the
                        whole field of view. Same models and folds (see also -n and --lowres)
  --save_proba          add this flag, to also save 4D model output (probabilities per class) :
                        proba_<prediction name> for the tissue, and for each sub-region model of -r in its
                        region folder (reg_*/, on the cropped grid of the region prediction, background
                        probability 1 outside the region mask)
  --regroup_regions     add this flag to regroup the tissue and sub-region predictions into one label map (All_lab_*)
                        at the end of the prediction (already existing predictions are not recomputed, so it can be
                        rerun with the same -i -o -m options to only regroup). Only the regions of the -r option of
                        this command are regrouped : all the wanted regions must be given with -r (ex: -r CSF then -r
                        WM --regroup_regions only regroups WM). Tissues without sub-region prediction are set to the
                        first final label of their region : CSF 1, WM 3, Cereb 5, Head 11, GM 39, Thal 239,
                        deep_nuclei 273, Skull 329, Lesion 353
  --slicer_scene        add this flag to write 3D Slicer scenes (.mrml) in the sub-folder slicer_scene of the output
                        folder : <name>_all_region.mrml shows all the predictions (tissue and each sub-region)
                        separately, organised by region and side ; <name>.mrml (with --regroup_regions) shows the merged
                        file All_lab_*. Same label names and colors in both. Existing predictions are not recomputed
                        (rerun with the same options to only write the scenes). Open with: Slicer --python-script
                        slicer_scene/open_scene.py slicer_scene/<scene>.mrml (computes the 3D surfaces)
  --zoom ZOOM           float, default 0 : the voxel size is read from the nifti header. x.x > 0 : the voxel size is
                        the header voxel size * x.x, per axis (!!without reslicing!!), ex: 1.3 enlarges the head by
                        30% (small baby heads), 0.8 shrinks it. -1 : automatic zoom = resolution of the final tissue
                        model (0.5mm model 4, 1mm with --lowres, 0.75mm models 2 3) / real voxel size, so that this
                        model sees the image without resampling (isotropic voxels only, with a zoom in [0.7 1.3],
                        otherwise error before any prediction). The models were trained with a scaling factor in [0.7
                        1.3]. The result is converted back to the original resolution and orientation
  --zoom_highres_only   with --zoom (x.x or -1) : the zoom is only applied to the models at the resolution of the
                        final tissue model (model 4 : the 0.5mm models), the other models (model 4 : the 1mm first
                        stage) see the header voxel size. Ex: a 0.35mm volume, zoomed for the 0.5mm models but not for
                        the 1mm one. Error with a single resolution model (models 0-3, --lowres)
  -nbworker NBWORKER    gpu only : number of worker processes reading/preprocessing and writing the cases (each one
                        holds a whole case in RAM), default is 4, reduce if memory issues. On cpu, at most 2 workers,
                        and the network uses all the available cpus
  --HR                  also save the segmentation at the resolution of the final tissue model, without interpolation
                        back to the input grid (prefix r05_ for model 4, r075_ for 0.75mm models)
```


## Model 4 (v0.4, tissue + regions) : choose what to download
The v0.4 weights are stored on [Hugging Face](https://huggingface.co/RomainValabregue/siam-model-v04) as separate
files (one per model and per fold): only the models needed by your command are downloaded (~20 GB for everything).

```bash
siam-pred -i INPUT -m 4                      # tissue (cascade 0.5mm) + all the region models
siam-pred -i INPUT -m 4 -r CSF,GM_allen,WM   # tissue + only these 3 region models
siam-pred -i INPUT -m 4 -r none              # tissue only
siam-pred -i INPUT -m 4 --fast               # same models, fewer tiles
siam-pred -i INPUT -m 4 --lowres             # no 0.5mm cascade stage : tissue at 1mm + all the region models, outputs siamV04_res1mm_*
siam-pred -i INPUT -m 4 --lowres -r none     # tissue only, at 1mm (only the low res model)
siam-pred -i INPUT -m 4 --lowres -r none -n 1  # very light version : first fold of the low res model only (ex: brain mask)
```
- `--lowres` : skips the second (0.5 mm) cascade stage. The tissue comes from the 1 mm model only and the region
  masks are taken from this 1 mm tissue. CSF, Head and deep_nuclei use their 1 mm region model (`*_P4`) instead of the
  0.5 mm one (`*_P2`) ; Lesion has only a 0.5 mm model for now. Mostly useful for inputs at ~1 mm.
  The 1 mm region models are separate weights : using both the default and the `--lowres` prediction downloads both versions.
  `_res1mm_` is added to the output prefix (folder `siamV04_res1mm`, files `siamV04_res1mm_*` ; with `-o test` :
  `siamV04test_res1mm_*`), so a default and a `--lowres` prediction of the same input never share (or reuse) a file.
- `--fast` : same models, resolution and folds, but the 0.5 mm cascade stage and the region models (not Lesion) are applied
  to tiles that overlap as little as possible instead of by one half. The cascade stage is also restricted to the head found
  by the 1 mm stage (+ 10 mm). The outputs have the same names as without `--fast`, and existing outputs are not
  recomputed : use another `-o` to compare both.
- `-r` : comma separated list of region names: CSF, GM_AssN (GM sub-regions from AssemblyNet), GM_allen, WM, Cereb, deep_nuclei, Thal, Head, Skull, Lesion
  (an unknown name prints the list of available regions)
- `-n N` : only the first N folds of each model are used (and downloaded)
- `--regroup_regions` : regroups the tissue and the sub-region predictions into one label map (`All_lab_*`)
  at the end of the prediction. The labels are fixed, whatever the `-r` selection: a tissue without sub-region prediction
  gets the first final label of its region (CSF 1, WM 3, Cereb 5, Head 11, GM 39, Thal 239, deep_nuclei 273, Skull 329, Lesion 353).
  Since existing predictions are not recomputed, you can rerun the same command with `--regroup_regions` to only do the regrouping.
  **All the wanted regions must be given with `-r`** (default: all): only the regions of the current command are regrouped,
  even if other region predictions exist in the output folder. Ex: `-r CSF`, then `-r WM --regroup_regions` only regroups WM
  (CSF keeps its tissue label 1) ; use `-r CSF,WM --regroup_regions` instead (CSF is not recomputed).
  GM sub-regions: **only one GM parcellation can be regrouped**, so `--regroup_regions` stops with an error if both
  `GM_AssN` and `GM_allen` are selected (as with the default `-r all`): choose one with `-r`. With `GM_AssN` the map is
  `All_lab_AssN_*` (labels of `SIAMpred/labels/All_lab_AssN_remaps.csv`). With `GM_allen` (ex `-r CSF,GM_allen,WM`)
  it is `All_lab_Allen_*`, labels of `SIAMpred/labels/All_lab_Allen_remaps.csv`: same order as the AssN table,
  the Allen GM labels from 39 (39-144) instead of the AssN ones (39-138), so **the next labels (hippocampus ... lesions)
  are shifted by 6**. Without GM region, the map is `All_lab_AssN_*`.
- `--slicer_scene` : writes [3D Slicer](https://www.slicer.org) scenes (tested with 5.12) in the sub-folder `slicer_scene`
  of the output folder. The two scenes differ by what they show, the label names and colors are the same:
  - `<prediction name>_all_region.mrml` shows **all the predictions separately**: the tissue prediction and each
    sub-region prediction (the cropped `reg_*` volumes), so both GM parcellations are in the same view.
  - `<prediction name>.mrml` (with `--regroup_regions`) shows **the merged file `All_lab_*`** (label map in the slice
    views and segmentation, hidden at start: ~350 segments, ~2 min of 3D), with the label maps `Lobes_GMAllen_*`,
    `Lobes_GMAssN_*`.

  Open a scene with the script written next to it (the scene must be given after the script):
  `Slicer --python-script slicer_scene/open_scene.py slicer_scene/<name>_all_region.mrml [--show GM,Skull]`.
  It computes the 3D surfaces of the shown segmentations, and of the others when their eye is clicked in the Data
  module. `--show` : regions shown at start, so the 3D surfaces computed at start (default GM ; names as in the Data
  module: GM, WM, Skull, Lesion, tissue ..., `all` or `none`). It also organises the regions by side, segments named
  without their `L_` / `R_` prefix, with one segmentation per lobe for GM (lobes from the label csv, written in
  `slicer_scene/segment_groups.json`):
  `Regions > L > Skull > Skull_diploe`, `Regions > L > GM > reg_GM_Allen > frontal > superior_frontal_gyrus`.
  The eye of `L` or `R` acts on all the regions ; right click > "Show only" isolates an item ; hovering a surface or an
  outline gives the label name. `--no-split` keeps one segmentation per region.
  Opening the `.mrml` alone (`Slicer <scene>.mrml`, or drag and drop) also works, without the side / lobe levels and
  without 3D surfaces until "Show 3D" in the Segmentations module.
  No image is written: the scenes read the nifti predictions directly, with paths relative to the scene folder, so keep
  the output folder structure (and the input image location) when moving the results. As with `--regroup_regions`,
  existing predictions are not recomputed: rerun the same command with `--slicer_scene` to only write the scenes.
  The colors come from the Slicer color tables `SIAMpred/labels/*_colormap1.ctbl` (looked up by label name).

## Model weights

The model weights are not part of the package: they are downloaded the first time a model is used, into
`~/siam_params` (or into the folder given by the environment variable `SIAM_MODEL_DIR`).
Size: model 4 (default, all regions and folds) : ~15 GB default, ~15 GB `--lowres`, ~20 GB for both
(the low res tissue model and the 1 mm region models are shared), less with `-r` or `-n` ; ~5 GB for model 3.
The size to download is printed before the download starts.

- For a shared install (multiple users), set `SIAM_MODEL_DIR` to a common folder and download the weights in advance with
  `python SIAMpred/download_model_weights.py` (same `-m`, `-r`, `-n`, `--lowres` options as `siam-pred`, ex:
  `python SIAMpred/download_model_weights.py -m 4 -r CSF,GM_allen,WM -n 1`).
  Then users only need `export SIAM_MODEL_DIR=...` before running `siam-pred`.
- Model 4: the list of the Hugging Face repo files is cached in `siam_model_v04/hf_repo_files.txt`: once the files are
  downloaded, no internet connection is needed. Delete this file to see new models added on Hugging Face.
- Docker / Singularity: the weights go to `/models` in the container, mount a host folder there
  (see [Installation](installation.md#docker-or-singularity)).

## Zoom (`--zoom`)

- `--zoom 0` (default) : the voxel size is read from the nifti header.
- `--zoom x.x` : the voxel size given to the model is the header voxel size multiplied by x.x, on each axis, without
  reslicing: this is a zoom of the head. `--zoom 1.3` enlarges the head by 30 % (in each direction), `--zoom 0.8`
  shrinks it by 20 %. Useful for small heads: for newborn brains, use a zoom of ~1.4 to get a Total Intracranial Volume
  similar to an adult brain. Since each axis is multiplied, anisotropic inputs keep their anisotropy
  (ex: 0.5x0.5x2 mm with `--zoom 1.2` gives 0.6x0.6x2.4 mm). `--zoom 1` is the same as the default.
- `--zoom -1` : automatic zoom, computed for each input: zoom = resolution of the final tissue model / real voxel size,
  with the resolution of the final tissue model = 0.5 mm for model 4, 1 mm with `--lowres`, 0.75 mm for models 2 and 3.
  This zoom is applied to all the models of the prediction (same head size for all), and the final tissue model sees the
  image at exactly its own resolution: no resampling (and no nearest neighbour interpolation back of the labels, which can
  lose small structures). Ex: a 0.6 mm input with model 4 gets a zoom of 0.83, a 0.9 mm input with `--lowres` a zoom of 1.11.
  It needs isotropic voxels (less than 5 % difference between the 3 dimensions) and a zoom in the training range
  [0.7 1.3], so a voxel size in [0.385 0.71] mm for model 4, [0.77 1.43] mm with `--lowres`, [0.58 1.07] mm for models 2 and 3.
  Otherwise the prediction stops with an explicit error, before predicting anything (all the inputs are checked first):
  reslice the volume to an isotropic voxel size in this range, or use `--zoom 0` or `--zoom x.x`.

- `--zoom_highres_only` (with `--zoom x.x` or `--zoom -1`, model 4 with its two resolutions) : the zoom is only applied to
  the models at the resolution of the final tissue model (0.5 mm cascade stage and 0.5 mm region models); the 1 mm first
  stage sees the header voxel size (no zoom), which may give fewer errors for inputs far from 1 mm. Ex: a 0.35 mm volume
  zoomed for the 0.5 mm models only. With `--zoom -1`, the range check applies to the 0.5 mm model (voxel size in
  [0.385 0.71] mm). Error with a single resolution model (models 0-3, `--lowres`).

The previous option `-voxelsize x.x` (voxel size forced to x.x mm isotropic) is replaced by `--zoom`:
`-voxelsize x.x` on an isotropic image with a voxel size v is now `--zoom x.x/v`.

Note: the prediction always reorients the image to canonical (RAS) and resamples it to the model resolution
(0.75 mm for models 2 and 3, 1 mm and 0.5 mm for model 4); the labels are then resampled back to the original grid and orientation.

**Warning**: the models were trained with a scaling factor in the range [0.7 1.3]. A zoom outside this range
will probably start failing (a warning is printed).
