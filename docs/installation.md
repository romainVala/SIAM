[← back to the README](../README.md)

# Installation

## Requirements

- Python >= 3.11 (required by nnU-Net >= 2.9; the python dependencies, torch, nnunetv2, torchio ..., are installed by pip)
- nnU-Net (`nnunetv2`) >= 2.9 for model 4: its weights are `.safetensors` files, that older nnU-Net versions
  (2.8.1 and before, the latest on PyPI) cannot read. See [nnU-Net version](#nnu-net-version)
- a GPU with more than 12 GB of memory is recommended; CPU works but is much slower (see [Memory needs](#memory-needs))
- disk space for the model weights: ~15 GB for the default model 4 (all regions), ~20 GB with the `--lowres` models too, ~5 GB for model 3
  (see [Model weights](usage.md#model-weights))

## Local installation

1. Clone this repository:
   ```bash
   git clone https://github.com/romainVala/SIAM
   cd SIAM
   ```
2. Create a fresh environment with python >= 3.11 and install SIAM in it (pick one).
   A new environment avoids mixing with an older nnunetv2 already installed elsewhere.

   **conda**
   ```bash
   conda create -n siam python=3.12 -y
   conda activate siam
   pip install -e .
   ```
   **venv** (needs a python >= 3.11 on the machine, check with `python3 --version`)
   ```bash
   python3.12 -m venv ~/venvs/siam
   source ~/venvs/siam/bin/activate
   pip install -e .
   ```
   **uv** (fast, can download python itself)
   ```bash
   uv venv --python 3.12 ~/venvs/siam
   source ~/venvs/siam/bin/activate
   uv pip install -e .
   ```
   On a GPU machine, if the default torch wheel does not match your CUDA driver, first install torch from the
   [PyTorch index](https://pytorch.org/get-started/locally/), for instance
   `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126`, then `pip install -e .`.

   `pip install -e .` also installs the right nnU-Net version (a pinned commit of the nnU-Net GitHub master, see
   [nnU-Net version](#nnu-net-version)), replacing an older nnunetv2 already installed in the environment.
   When testing on Windows, I had to remove the -e flag... (no idea why)

3. The model weights are downloaded the first time you run a prediction, see [Model weights](usage.md#model-weights)
   (download location, shared install with `SIAM_MODEL_DIR`).

## nnU-Net version

The model 4 (v0.4) weights are stored as `.safetensors` checkpoints, which are only read by nnU-Net >= 2.9.
nnU-Net 2.9 is not on PyPI yet, so `pyproject.toml` (and the `Dockerfile`) install a pinned commit of the
nnU-Net master, which requires python >= 3.11. Model 3 (`-m 3`, `.pth` checkpoints) works with any nnU-Net >= 2.5.1.

With an older nnunetv2 already installed in the environment, model 4 stops with an error message that gives the
upgrade command.

## Docker or Singularity

### Use the image from Docker Hub
Ready-made images are published as [`romainvalabregue/siam`](https://hub.docker.com/r/romainvalabregue/siam):

| tag | content |
|---|---|
| `gpu`, `latest` | latest release, GPU (CUDA 12.6: Pascal to Hopper cards), ~7.5 GB |
| `cpu` | latest release, CPU only, ~1.6 GB |
| `v0.4-gpu`, `v0.4-cpu` | fixed version 0.4 |

   ```bash
   docker pull romainvalabregue/siam:gpu     # or :cpu
   ```
Then run it as below (replace `siam:gpu` by `romainvalabregue/siam:gpu`), or convert it for Singularity / Apptainer:
   ```bash
   singularity build siam.sif docker://romainvalabregue/siam:gpu
   ```
These images are built for x86_64 (amd64). For a recent card (Blackwell, RTX 50xx) or a Mac, build the image yourself.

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

Alternatively, you can try [MedMLX](https://medmlx.org/models/siam/), which reimplements the model's inference inside their tool.

## Memory needs

Execution time and memory usage depend on the input Field Of View (FOV), not much on the input resolution
(the image is resampled to the model resolution). Values below are for a large FOV covering the neck (166x240x256 mm³).

| | model 3 (`-m 3`) | model 4 (`-m 4`, default) |
|---|---|---|
| GPU | > 12 GB of GPU memory | to be measured |
| CPU, `-nbworker 8` | ~25 min, ~20 GB of RAM | to be measured |
| CPU, `-nbworker 1` | ~2h20, ~17 GB of RAM | to be measured |

Use `-nbworker 1` (or 2) if you run into memory issues: each worker holds a whole case in RAM.
