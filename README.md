# **SPEED**

The official PyTorch implementation of **SPEED: Structured kernel block pruning with filter groups for efficient and elastic SW-HW co-design in FPGA-based CNN accelerators** [Neurocomputing 2026].

## **Overview**

![Overall workflow of SPEED](Overall_Process_SPEED.png)

SPEED combines adaptive kernel merging (AKM), processing-unit-aware kernel block pruning (PU-KBP), and a pruning-aware FPGA accelerator to improve hardware utilization while reducing CNN computation.

- **Input:** Start with a CNN model and choose the processing-unit (PU) array configuration.
- **AKM training:** Train parallel convolution and grouped AKM branches to preserve important kernel information.
- **Weight merging:** Merge the trained AKM weights into the original convolution weights.
- **Global pruning:** Use kernel-block importance scores to determine global pruning thresholds.
- **Local pruning:** Remove aligned kernel blocks within filter groups while respecting PU-array constraints.
- **Hardware execution:** Supply the pruned weights and indices to the pruning module for efficient FPGA execution.

## **Implementation**

The PyTorch implementation is located in [`ImageNet/`](ImageNet/). Its principal components are:

| Component | Implementation | Role |
| --- | --- | --- |
| Model definitions | [`ImageNet/models/`](ImageNet/models/) | Baseline and modified CNNs; grouped convolution branches are implemented in `gc_resnet.py` and `gc_vgg.py`. |
| Training and validation | [`ImageNet/main.py`](ImageNet/main.py) | Builds the selected model, loads ImageNet data, trains with SGD, evaluates top-1/top-5 accuracy, and saves model `state_dict` checkpoints. |
| AKM weight utilities | [`ImageNet/fg_wt_generate.py`](ImageNet/fg_wt_generate.py), [`ImageNet/merge_wt.py`](ImageNet/merge_wt.py) | Prepare grouped-branch weights and merge trained auxiliary branches using model-specific modes. |
| PU-aware pruning | [`ImageNet/hw_pruning.py`](ImageNet/hw_pruning.py) | Computes importance-based thresholds and zeros kernel blocks under filter-group and pruning-multiple constraints. |
| Evaluation and analysis | [`ImageNet/eval.py`](ImageNet/eval.py), [`ImageNet/parameter_counter.py`](ImageNet/parameter_counter.py) | Evaluate supported classification models and inspect checkpoint sparsity. |

A typical research workflow is: **prepare a baseline checkpoint → train an AKM model → merge its branches → prune compatible weights → fine-tune and evaluate → deploy the resulting weights and indices**. Checkpoint keys, model architecture, and utility `--mode` must match at each step.

> **Scope of this repository:** The supplied `hw_pruning.py` targets YOLACT-style checkpoint keys such as `backbone.layers.*` and saves `yolact_base_0_10.pth`. It is not a generic ImageNet ResNet pruning command. The repository does not include the complete YOLACT training pipeline, an FPGA RTL/project, or an end-to-end hardware deployment script. The paper describes those broader experiments and hardware design.

## **Installation**

The following setup targets **Linux, Python 3.9, and an NVIDIA GPU**. The entry-point help commands were checked with Python 3.9, PyTorch 2.1.0, and torchvision 0.16.0; a full training or FPGA run was not verified. The original ImageNet README lists PyTorch 0.4.0, so exact reproduction of the original training environment requires its original dependencies and checkpoints.

Create an isolated environment from the repository root:

```bash
conda create -n speed python=3.9 -y
conda activate speed
python -m pip install --upgrade pip
```

Install a matching CUDA-enabled PyTorch/torchvision pair and the remaining dependencies:

```bash
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

The CUDA 11.8 wheel is an example; an NVIDIA driver compatible with the chosen PyTorch build is required. `main.py` calls `.cuda()` on its loss function, and pruning/merging scripts also use CUDA explicitly, so CPU-only execution is not supported as written.

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

## **How to Use**

Run the following commands from the repository root, after activating the environment. **ImageNet data and trained `.pth` checkpoints are not included in this repository.** Obtain them separately and use a checkpoint compatible with the selected model.

### 1. Prepare ImageNet

Arrange the ImageNet training and validation images in class subdirectories:

```text
/path/to/imagenet/
├── train/<class-id>/*.JPEG
└── val/<class-id>/*.JPEG
```

**Current path limitation:** `ImageNet/data_loader.py` currently uses the absolute paths `/data/imagenet/imagenet/train` and `/data/imagenet/imagenet/val`. Because these paths start with `/`, Python ignores the `--data` root passed to `os.path.join`. To use another location, first edit those two lines in `ImageNet/data_loader.py` to:

```python
traindir = os.path.join(root, 'train')
valdir = os.path.join(root, 'val')
```

Both directories are constructed even for evaluation. The commands below assume this path change has been made, or that the data already exists at the hard-coded paths.

### 2. Train and validate a classifier

```bash
mkdir -p ImageNet/weights
cd ImageNet
python main.py --data /path/to/imagenet --arch resnet18 \
  --epochs 90 --batch_size 64 --lr 0.01 --workers 4 --save weights/
```

This example starts a ResNet-18 from scratch; it does not by itself reproduce the paper's AKM or PU-KBP results. For initial sparsity regularization, add `--sr --s 0.0001`. The script saves `Current_resnet18.pth` and, when validation improves, `Best_resnet18.pth` under `--save`.

### 3. Evaluate a compatible checkpoint

```bash
# Run from ImageNet/; use a checkpoint matching --arch and its state_dict layout.
python main.py --data /path/to/imagenet --arch resnet18 \
  --resume weights/Best_resnet18.pth --evaluate --batch_size 64
```

The validation output reports `Prec@1` and `Prec@5`. `--resume` loads model weights only; it does not restore optimizer state or epoch. **The training loop currently records the top-1 value in its displayed training top-5 meter**; use validation output for top-5. GPU checkpoints saved with `DataParallel` require matching `module.*` keys when loaded.

### 4. Prune a compatible YOLACT-style checkpoint

```bash
# Run from ImageNet/ with a compatible YOLACT state_dict and CUDA available.
mkdir -p pruned
python hw_pruning.py --path /path/to/yolact_checkpoint.pth \
  --ratio 0.35 --filter_group 32 --prune_multiple 16 --alpha 0.9 \
  --save pruned/
```

The script writes `pruned/yolact_base_0_10.pth`. Its input is a checkpoint **file**, whereas `--save` is a directory. It expects specific YOLACT keys and matching tensor shapes; it cannot be used as-is with the ResNet-18 checkpoint from step 2. YOLACT training and evaluation are not supplied here.

For all supported options:

```bash
python main.py --help
python eval.py --help
python hw_pruning.py --help
```

## **Arguments**

**`main.py`**

| Argument | Description |
| --- | --- |
| `--data DIR` | ImageNet root after adapting the hard-coded paths described above. |
| `--arch ARCH` | Model architecture; examples include `resnet18`, `resnet50`, and `gc_resnet18`. |
| `--epochs N`, `--start_epoch N` | Total epoch limit and manually selected starting epoch. |
| `--batch_size N`, `--workers N` | Mini-batch size and data-loader worker count. |
| `--lr LR`, `--momentum M`, `--weight-decay W` | SGD learning rate, momentum, and weight decay. |
| `--resume PATH`, `--evaluate` | Load a model `state_dict` and optionally evaluate without training. |
| `--save DIR`, `--save_interval_epoch N` | Output directory and optional periodic checkpoint interval; create the directory first. |
| `--sr`, `--s S`, `--fine_tuning` | Enable sparsity regularization, set its scale, and mask gradients at zero-valued weights. |

---

**`hw_pruning.py`**

| Argument | Description |
| --- | --- |
| `--path FILE`, `--save DIR` | Input YOLACT-style checkpoint file and output directory. |
| `--ratio R` | Target ratio used to select global thresholds; actual sparsity can differ due to rounding and layer constraints. |
| `--filter_group N`, `--prune_multiple N` | Filter-group size and pruning granularity. Defaults are 32 and 16, respectively. |
| `--alpha A` | Weight in the L1/cosine-based importance score; default is `0.9`. |

## **Results**

![SPEED evaluation results](Evaluation_Results.png)
