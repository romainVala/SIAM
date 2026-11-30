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

### Model 4 (v0.4, tissue + regions) : choose what to download
The v0.4 weights are stored on [hugging face](https://huggingface.co/RomainValabregue/siam-model-v04) as separate
files (one per model and per fold): only the models needed by your command are downloaded (~20G for everything).

```bash
siam-pred -i INPUT -m 4                      # tissue (cascade 0.5mm) + all the region models
siam-pred -i INPUT -m 4 -r CSF,GM_allen,WM   # tissue + only these 3 region models
siam-pred -i INPUT -m 4 -r none              # tissue only
siam-pred -i INPUT -m 4 --lowres             # tissue only, at 1mm (only the low res model), same output names
siam-pred -i INPUT -m 4 --lowres -n 1        # very light version : first fold of the low res model only (ex: brain mask)
```
- `-r` : comma separated list of region names: CSF, GM_AssN (GM sub-regions from AssemblyNet), GM_allen, WM, Cereb, deep_nuclei, Thal, Head, Skull, Lesion
  (an unknown name prints the list of available regions)
- `-n N` : only the first N folds of each model are used (and downloaded)
- the list of the repo files is cached in `siam_model_v04/hf_repo_files.txt` : once the files are downloaded, no
  internet connection is needed. Delete this file to see new models added on hugging face.

- `--regroup_regions` : regroups the tissue and the sub-region predictions into one label map (`All_lab_*`)
  at the end of the prediction. The labels are fixed, whatever the `-r` selection: a tissue without sub-region prediction
  gets the first final label of its region (CSF 1, WM 3, Cereb 5, Head 11, GM 39, Thal 239, deep_nuclei 273, Skull 329, Lesion 353).
  Since existing predictions are not recomputed, you can rerun the same command with `--regroup_regions` to only do the regrouping.

To download in advance (shared install with `SIAM_MODEL_DIR`), the same options work with
`python SIAMpred/download_model_weights.py -m 4 -r CSF,GM_allen,WM -n 1`

### Voxel size (`-voxelsize`)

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

## All usage

Output of `siam-pred -h`:

```
usage: siam-pred [-h] -i INPUT [-o OUTPUT] [-device DEVICE] [--verbose] [-m MODEL] [-n NB_FOLD] [-r REGION] [--lowres]
                 [--save_proba] [--regroup_regions] [-voxelsize VOXELSIZE] [-nbworker NBWORKER] [--HR]

options:
  -h, --help            show this help message and exit
  -i, --input INPUT     input. Can be either a single file name or an input folder. If file: must be nifti (.nii.gz)
                        and can only be 3D. No support for 4d images, use fslsplit to split 4d sequences into 3d
                        images. If folder: all files ending with .nii.gz within that folder will be brain extracted.
  -o, --output OUTPUT   Optional. A relative string is added to the output prefix (outputs in <input
                        folder>/<prefix><string>). An absolute path is used as the output folder (default prefix
                        kept).
  -device DEVICE        used to set on which device the prediction will run. Can be 'cuda' (=GPU), 'cpu' or 'mps'.
                        Default: cuda
  --verbose             Talk to me.
  -m, --model MODEL     Optional: For local use only : An integer to specify which model use -1 to have version 0.1
                        model
  -n, --nb_fold NB_FOLD
                        Optional: int between 1 and 4. use 1 to make quick prediction using only the first fold of
                        each model (only this fold is downloaded). default is 0, it will take all 5 folds
  -r, --region REGION   Optional (model 4): comma separated list of the region models to run (only those are
                        downloaded), ex: -r CSF,GM_allen,WM available:
                        CSF,GM_AssN,GM_allen,WM,Cereb,deep_nuclei,Thal,Head,Skull,Lesion default is all, use -r none
                        for the tissue only. An unknown name prints the list of the available regions (note the Lesion
                        region, to add Lesion detection)
  --lowres              model 4 only : only the low resolution (1mm) tissue prediction, no region (only the low res
                        model is downloaded). Same output names as the complete prediction. With -n 1 this is a very
                        light version (ex: for a brain mask)
  --save_proba          add this flag, to also save 4D model output (probabilities per class)
  --regroup_regions     add this flag to regroup the tissue and sub-region predictions into one label map (All_lab_*)
                        at the end of the prediction (already existing predictions are not recomputed, so it can be
                        rerun with the same -i -o -m options to only regroup). Tissues without sub-region prediction
                        are set to the first final label of their region : CSF 1, WM 3, Cereb 5, Head 11, GM 39, Thal
                        239, deep_nuclei 273, Skull 329, Lesion 353
  -voxelsize VOXELSIZE  float default 0. Important for too small head size (compare to adult ) if not zero, this will
                        set the nifit header voxel resolution (!!without reslicing!!) to isotropic resolution with the
                        given value. This is equivalent to apply a zoom factor, but changing only the nifti header
                        avoid an extra interpolation. The result is converted back to original resolution and
                        orientation
  -nbworker NBWORKER    gpu only : number of worker processes reading/preprocessing and writing the cases (each one
                        holds a whole case in RAM), default is 4, reduce if memory issues. On cpu, at most 2 workers,
                        and the network uses all the available cpus
  --HR                  SAve HR (model 0.5)
```
