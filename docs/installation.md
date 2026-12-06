[← back to the README](../README.md)

# Installation

## Requirements

- Python >= 3.10 (the python dependencies, torch, nnunetv2, torchio ..., are installed by pip)
- nnU-Net (`nnunetv2`) >= 2.9 for model 4: its weights are `.safetensors` files, that older nnU-Net versions
  (2.8.1 and before, the latest on PyPI) cannot read. See [nnU-Net version](#nnu-net-version)
- a GPU with more than 12 GB of memory is recommended; CPU works but is much slower (see [Memory needs](#memory-needs))
- disk space for the model weights: ~5 GB for the default model, up to ~20 GB for `-m 4`
  (see [Model weights](usage.md#model-weights))

## Local installation

1. Clone this repository:
   ```bash
   git clone https://github.com/romainVala/SIAM
   ```
2. Go into the repository (the folder with the pyproject.toml file) and install:
   optionally create a conda env before the following commande 
   ```
   pip install -e .
   ```
   when testing on windows, I had to remove the -e flag ... (no idea why)

   This also installs the right nnU-Net version (a pinned commit of the nnU-Net GitHub master, see
   [nnU-Net version](#nnu-net-version)), replacing an older nnunetv2 already installed in the environment.

3. The model weights are downloaded the first time you run a prediction, see [Model weights](usage.md#model-weights)
   (download location, shared install with `SIAM_MODEL_DIR`).

## nnU-Net version

The model 4 (v0.4) weights are stored as `.safetensors` checkpoints, which are only read by nnU-Net >= 2.9.
nnU-Net 2.9 is not on PyPI yet, so `pyproject.toml` (and the `Dockerfile`) install a pinned commit of the
nnU-Net master. Model 3 (`-m 0`, `.pth` checkpoints) works with any nnU-Net >= 2.5.1.

If you install SIAM in an environment that already has an older nnunetv2 (for instance a conda env with
nnunetv2 2.8.1 from PyPI), model 4 stops with:
```
RuntimeError: The model .../ has .safetensors checkpoints, which nnU-Net 2.8.1 (...) cannot read : nnU-Net >= 2.9 is needed
```
Upgrade nnU-Net in that environment (or re-run `pip install -e .` from the repository):
```bash
pip install "nnunetv2 @ https://github.com/MIC-DKFZ/nnUNet/archive/9920db74331c3a8a6813357c9ba4fde5e5104998.tar.gz"
python -c "import importlib.metadata as m; print(m.version('nnunetv2'))"   # should print 2.9.0
```
If you work with your own clone of nnU-Net (`pip install -e` of nnUNet), update it to the current master instead.

## Docker or Singularity

### Build the image
The same `Dockerfile` builds a GPU or a CPU image (the CPU one is much smaller):
   ```bash
   docker build -t siam:gpu .                                  # GPU, CUDA 12.6 (Pascal to Hopper cards), ~7.5 GB
   docker build --build-arg TORCH_VARIANT=cu128 -t siam:gpu .  # GPU, for recent cards (Blackwell, RTX 50xx)
   docker build --build-arg TORCH_VARIANT=cpu -t siam:cpu .    # CPU only, ~1.6 GB
   ```

### Run
The model weights are not in the image: they are downloaded at the first run into `/models` (`SIAM_MODEL_DIR=/models`
in the image, see [Model weights](usage.md#model-weights)). Mount a host folder there so they are kept between runs:
   ```bash
   # GPU (needs the NVIDIA container toolkit)
   docker run --rm --gpus all --shm-size=8g -u $(id -u):$(id -g) \
       -v ~/siam_params:/models -v $PWD:/data siam:gpu -i /data/my_image.nii.gz
   # CPU
   docker run --rm --shm-size=8g -u $(id -u):$(id -g) \
       -v ~/siam_params:/models -v $PWD:/data siam:cpu -i /data/my_image.nii.gz -device cpu
   ```
   `-u $(id -u):$(id -g)` makes the output files belong to you instead of root.

### Singularity / Apptainer
   ```bash
   singularity build siam.sif docker-daemon://siam:gpu
   singularity exec --nv -B ~/siam_params:/models -B $PWD:/data siam.sif siam-pred -i /data/my_image.nii.gz
   ```
   With limited disk space on $HOME or /tmp, set `SINGULARITY_TMPDIR` and `SINGULARITY_CACHEDIR` to a location with enough space.

## Apple Silicon (Metal / MPS)

To be tested:
```bash
siam-pred -i INPUT_FILENAME -device mps -nbworker 1
```

Alternatively, you can try [MedMLX](https://medmlx.org/models/siam/) who reimplement the model's inference inside their tool.

## Memory needs

Execution time and memory usage depend on the input Field Of View (FOV), not much on the input resolution
(the image is resampled to the model resolution). Values below are for a large FOV covering the neck (166x240x256 mm³).

| | model 3 (`-m 0`) | model 4 (`-m 4`) |
|---|---|---|
| GPU | > 12 GB of GPU memory | to be measured |
| CPU, `-nbworker 8` | ~25 min, ~20 GB of RAM | to be measured |
| CPU, `-nbworker 1` | ~2h20, ~17 GB of RAM | to be measured |

Use `-nbworker 1` (or 2) if you run into memory issues: each worker holds a whole case in RAM.
