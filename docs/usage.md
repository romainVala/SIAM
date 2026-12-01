[← back to the README](../README.md)

# How to use it

## Quick usage

```bash
siam-pred -i INPUT_FILENAME 
```

INPUT_FILENAME must be a nifti file containing 3D volume data. 4D image sequences are not supported 


```bash
siam-pred -i INPUT_FOLDER -o OUTPUT_PREFIX -m 4
```

The above command will look for all nifti files in the INPUT_FOLDER
and save the predictions in a sub-folder containing the OUTPUT_PREFIX name.
if `-o` is not specify, result are store in the same folder, with a prefix
if `-o` is an absolute path (ex: `-o /data/siam_out`), it is used as the output folder (created if needed)
and the output files keep the default model prefix
-m model number (default 0 = model 3, possible values 0, 1, 2, 4)

Already existing outputs are not recomputed: a model is skipped when all its outputs exist,
so a command can be rerun safely, for instance to add a region or to only regroup the labels.

## All usage

Output of `siam-pred -h`:

```
usage: siam-pred [-h] -i INPUT [-o OUTPUT] [-device DEVICE] [--verbose] [-m MODEL] [-n NB_FOLD] [-r REGION] [--lowres]
                 [--save_proba] [--regroup_regions] [-voxelsize VOXELSIZE] [-nbworker NBWORKER] [--HR]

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
  -m, --model MODEL     Optional: model number : 0 (default, model 3), 1, 2 or 4 (soon the default)
  -n, --nb_fold NB_FOLD
                        Optional: only the first N folds of each model are used (and downloaded). Use 1 for a quick
                        prediction. Default is 0 : all the folds
  -r, --region REGION   Optional (model 4): comma separated list of the region models to run (only those are
                        downloaded), ex: -r CSF,GM_allen,WM available:
                        CSF,GM_AssN,GM_allen,WM,Cereb,deep_nuclei,Thal,Head,Skull,Lesion default is all, use -r none
                        for the tissue only. An unknown name prints the list of the available regions (note the Lesion
                        region, to add Lesion detection)
  --lowres              model 4 only : skip the second (0.5mm) cascade stage : the tissue is predicted at 1mm by the
                        low res model only, and the region models (-r, default all) use this 1mm tissue segmentation
                        (region models at 0.5mm still run at 0.5mm). Faster, same output names as the complete
                        prediction. --lowres -r none : tissue only, with -n 1 this is a very light version (ex: for a
                        brain mask)
  --save_proba          add this flag, to also save 4D model output (probabilities per class)
  --regroup_regions     add this flag to regroup the tissue and sub-region predictions into one label map (All_lab_*)
                        at the end of the prediction (already existing predictions are not recomputed, so it can be
                        rerun with the same -i -o -m options to only regroup). Tissues without sub-region prediction
                        are set to the first final label of their region : CSF 1, WM 3, Cereb 5, Head 11, GM 39, Thal
                        239, deep_nuclei 273, Skull 329, Lesion 353
  -voxelsize VOXELSIZE  float, default 0 : the voxel size is read from the nifti header. x.x > 0 : the header voxel
                        size is replaced by x.x mm isotropic (!!without reslicing!!), equivalent to a zoom (ex: small
                        baby heads). -1 (model 4 only) : header voxel size kept for the low res (1mm) models, set to
                        0.5mm for the high res models to avoid the resampling. The models were trained with a scaling
                        factor in [0.7 1.3]. The result is converted back to the original resolution and orientation
  -nbworker NBWORKER    gpu only : number of worker processes reading/preprocessing and writing the cases (each one
                        holds a whole case in RAM), default is 4, reduce if memory issues. On cpu, at most 2 workers,
                        and the network uses all the available cpus
  --HR                  also save the segmentation at the resolution of the final tissue model, without interpolation
                        back to the input grid (prefix r05_ for model 4, r075_ for 0.75mm models)
```


## Model 4 (v0.4, tissue + regions) : choose what to download
The v0.4 weights are stored on [hugging face](https://huggingface.co/RomainValabregue/siam-model-v04) as separate
files (one per model and per fold): only the models needed by your command are downloaded (~20G for everything).

```bash
siam-pred -i INPUT -m 4                      # tissue (cascade 0.5mm) + all the region models
siam-pred -i INPUT -m 4 -r CSF,GM_allen,WM   # tissue + only these 3 region models
siam-pred -i INPUT -m 4 -r none              # tissue only
siam-pred -i INPUT -m 4 --lowres             # no 0.5mm cascade stage : tissue at 1mm + all the region models, same output names
siam-pred -i INPUT -m 4 --lowres -r none     # tissue only, at 1mm (only the low res model)
siam-pred -i INPUT -m 4 --lowres -r none -n 1  # very light version : first fold of the low res model only (ex: brain mask)
```
- `--lowres` : skips the second (0.5 mm) cascade stage. The tissue comes from the 1 mm model only and the region
  masks are taken from this 1 mm tissue. CSF, Head and deep_nuclei have a 0.5 mm (`_P2`) and a 1 mm (`_P4`) model:
  the default prediction uses the 0.5 mm ones, `--lowres` the 1 mm ones. Lesion only exists at 0.5 mm.
  Mostly useful for inputs at ~1 mm.
- `-r` : comma separated list of region names: CSF, GM_AssN (GM sub-regions from AssemblyNet), GM_allen, WM, Cereb, deep_nuclei, Thal, Head, Skull, Lesion
  (an unknown name prints the list of available regions)
- `-n N` : only the first N folds of each model are used (and downloaded)
- `--regroup_regions` : regroups the tissue and the sub-region predictions into one label map (`All_lab_*`)
  at the end of the prediction. The labels are fixed, whatever the `-r` selection: a tissue without sub-region prediction
  gets the first final label of its region (CSF 1, WM 3, Cereb 5, Head 11, GM 39, Thal 239, deep_nuclei 273, Skull 329, Lesion 353).
  Since existing predictions are not recomputed, you can rerun the same command with `--regroup_regions` to only do the regrouping.

## Model weights

The model weights are not part of the package: they are downloaded the first time a model is used, into
`~/siam_params` (or into the folder given by the environment variable `SIAM_MODEL_DIR`).
Size: ~5 GB for the default model, up to ~20 GB for `-m 4` (all regions and folds), less with `-r`, `-n` or `--lowres`.
The size to download is printed before the download (total and per model). For `-m 4`, only the missing files of the
models needed by the command are downloaded: ~14 GB for a first `--lowres` run (low res tissue + 1 mm regions), then
~5 GB more for a default run (cascade 0.5 mm tissue + the 0.5 mm CSF, Head and deep_nuclei models).

- For a shared install (multiple users), set `SIAM_MODEL_DIR` to a common folder and download the weights in advance with
  `python SIAMpred/download_model_weights.py` (same `-m`, `-r`, `-n`, `--lowres` options as `siam-pred`, ex:
  `python SIAMpred/download_model_weights.py -m 4 -r CSF,GM_allen,WM -n 1`).
  Then users only need `export SIAM_MODEL_DIR=...` before running `siam-pred`.
- Model 4: the list of the hugging face repo files is cached in `siam_model_v04/hf_repo_files.txt`: once the files are
  downloaded, no internet connection is needed. Delete this file to see new models added on hugging face
  (a cache written by an older version, without the file sizes, is refreshed automatically once).
- Docker / Singularity: the weights go to `/models` in the container, mount a host folder there
  (see [Installation](installation.md#docker-or-singularity)).

## Voxel size (`-voxelsize`)

- `-voxelsize 0` (default) : the voxel size is read from the nifti header.
- `-voxelsize x.x` : the header voxel size is ignored and replaced by x.x mm (isotropic), without reslicing: this is a zoom
  of the head. Useful for small heads: for newborn brains, multiply the voxel size by ~1.4 to get a Total Intracranial Volume
  similar to an adult brain. Only use it with (nearly) isotropic inputs.
- `-voxelsize -1` (model 4 only) : the header voxel size is kept for the low resolution (1 mm) models (no zoom), and set to
  0.5 mm for the high resolution models, to avoid the resampling (and the nearest neighbour interpolation back of the labels,
  which can lose small structures). Best for inputs with an isotropic resolution close to 0.5 mm.

Note: the prediction always reorients the image to canonical (RAS) and resamples it to the model resolution
(0.75 mm for models 2 and 3, 1 mm and 0.5 mm for model 4); the labels are then resampled back to the original grid and orientation.

**Warning**: the models were trained with a scaling factor in the range [0.7 1.3]. Changing the voxel size beyond
(real voxel size / forced voxel size outside this range) will probably start failing.
