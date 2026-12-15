<h1 align="center">PhysDuo: Learning Self and Pairwise Contact Dynamics for Compositional Multi-Object Simulation</h1>

<p align="center">
  <a href="https://arxiv.org/pdf/2612.16958"><img alt="arXiv paper (PDF)" height="26" src="https://img.shields.io/badge/arXiv-Paper-B31B1B?logo=arxiv&amp;logoColor=white"></a>
  <a href="https://zhuomanliu.github.io/PhysDuo"><img alt="Project Page" height="26" src="https://img.shields.io/badge/Project%20Page-Website-71A82F?logo=googlechrome&amp;logoColor=white"></a>
  <a href="https://huggingface.co/datasets/zmliu1122/physduo"><img alt="Hugging Face dataset" height="26" src="https://img.shields.io/badge/Hugging%20Face-Dataset-1682BE?logo=huggingface"></a>
  <a href="https://huggingface.co/zmliu1122/physduo"><img alt="Hugging Face checkpoints" height="26" src="https://img.shields.io/badge/Hugging%20Face-Checkpoints-1682BE?logo=huggingface"></a>
</p>

<p align="center">
  <img src="https://github.com/user-attachments/assets/255c84da-5fe6-4f0d-93ea-5b1d3e6bd05b" alt="PhysDuo teaser" width="100%">
</p>

## 🧩 Method

<p align="center">
  <img src="https://github.com/user-attachments/assets/e1401a93-2116-4cba-b711-fd9b79600bf3" alt="PhysDuo architecture for self dynamics and pairwise contact" width="100%">
</p>

## 🛠️ Installation

This setup uses Python 3.10 and the CUDA 12.1 build of PyTorch 2.5.1.

```bash
conda create -n physduo python=3.10 -y
conda activate physduo
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt 'huggingface_hub>=0.34,<1'
python -c "import torch; print(torch.__version__, 'CUDA available:', torch.cuda.is_available())"
```

## 🚀 Quick start

**1. Download the Pair checkpoint and trajectories.** Extract the archive under `datasets/kubric/`. The repository includes the collision meshes and split lists.

```bash
hf download zmliu1122/physduo checkpoints/pair.pt --local-dir .

mkdir -p datasets/kubric/archives
hf download zmliu1122/physduo movib-dual-collision-f481_points_h5.tar \
  --repo-type dataset --local-dir datasets/kubric/archives
tar -xf datasets/kubric/archives/movib-dual-collision-f481_points_h5.tar -C datasets/kubric
```

**2. Predict collision on a single GPU.** Use a stride of 10 frames and a horizon of 50 raw frames.

```bash
python infer.py --evaluate --benchmark pair \
  --data datasets/kubric/movib-dual-collision-f481_points_h5 \
  --checkpoint checkpoints/pair.pt --max-scenes 1 --strides 10 --horizons 50 \
  --output-dir outputs/quickstart
```

**3. Inspect the prediction.** The command saves the metrics in `outputs/quickstart/metrics.json` and the rollout in `outputs/quickstart/rollouts/`. The predicted and ground-truth point clouds share the same object, frame, and point ordering.

```python
from pathlib import Path
import numpy as np

path = next(Path("outputs/quickstart/rollouts").glob("*.npz"))
with np.load(path) as scene:
    print("Raw frames:", scene["raw_frames"])
    print("Prediction:", scene["prediction"].shape)  # objects, frames, points, xyz
    print("Ground truth:", scene["ground_truth"].shape)
```

## 📊 Evaluation

For zero-shot evaluation on MOVi-A, MOVi-B, or MOVi-S, use `pair.pt`. To evaluate a model trained on the target split, use the matching MOVi checkpoint (e.g., `movia.pt` for MOVi-A). Both the Pair and MOVi checkpoints include the frozen Self model.

| Dataset | `--benchmark` | `--data` (under `datasets/kubric/`) | `--checkpoint` (under `checkpoints/`) |
| --- | --- | --- | --- |
| Single | `self` | `movib-single-f481_verts_h5` | `self.pt` |
| Pair | `pair` | `movib-dual-collision-f481_points_h5` | `pair.pt` |
| MOVi-A | `movia` | `MOVi-A_verts_h5` | `pair.pt` or `movia.pt` |
| MOVi-B | `movib` | `MOVi-B_verts_h5` | `pair.pt` or `movib.pt` |
| MOVi-S | `movis` | `MOVi-spheres_verts_h5` | `pair.pt` or `movis.pt` |

This example downloads MOVi-A and all released checkpoints. For another dataset, set `variant` to its directory name in the table.

```bash
variant=MOVi-A_verts_h5
mkdir -p datasets/kubric/archives
hf download zmliu1122/physduo "${variant}.tar" --repo-type dataset --local-dir datasets/kubric/archives
tar -xf "datasets/kubric/archives/${variant}.tar" -C datasets/kubric
hf download zmliu1122/physduo --include 'checkpoints/*.pt' 'checkpoints/manifest.json' --local-dir .
```

Evaluate the Pair and MOVi-A checkpoints on the same held-out MOVi-A scenes. The loop uses the full split and the default strides (1, 5, 10) and raw-frame horizons (50, 100, 200, 300, 400).

```bash
for model in pair movia; do
  python infer.py --evaluate --benchmark movia \
    --data datasets/kubric/MOVi-A_verts_h5 --checkpoint "checkpoints/${model}.pt" \
    --output-dir "outputs/${model}-on-movia"
done
```

The evaluator saves a rollout for each scene and reports position RMSE, orientation RMSE, and volumetric IoU. For multi-object scenes, it also reports penetration and momentum error. Use a separate output directory for each model and benchmark.

## 🏋️ Training

Download and extract the dataset for each stage you want to run. The commands below use two GPUs and save checkpoints under `outputs/train/`.

**Self dynamics.** Train the Self model on the Single dataset for 40,000 optimizer steps.

```bash
torchrun --standalone --nproc-per-node=2 train_self.py \
  --config configs/self.yaml --data datasets/kubric/movib-single-f481_verts_h5 \
  --output outputs/train/self.pt
```

**Pairwise contact.** Keep the Self model frozen and train the contact model on Pair for 15,000 optimizer steps. To use the released Self checkpoint, set `--self-checkpoint` to `checkpoints/self.pt`.

```bash
torchrun --standalone --nproc-per-node=2 train_pair.py \
  --config configs/pair.yaml --data datasets/kubric/movib-dual-collision-f481_points_h5 \
  --self-checkpoint outputs/train/self.pt --output outputs/train/pair.pt
```

**MOVi scene training.** Start with a new contact model and the Self model pretrained on Single. Keep Self frozen while training the contact model on MOVi-A for 15,000 optimizer steps using composed scene predictions.

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 train_scene.py \
  --config configs/movi.yaml --data datasets/kubric/MOVi-A_verts_h5 \
  --self-checkpoint checkpoints/self.pt --output outputs/train/movia
```

For MOVi-B or MOVi-S, change the data directory and choose a new output directory. The scene trainer saves numbered checkpoints. For example, to evaluate the MOVi-A model after 15,000 steps, pass `--checkpoint outputs/train/movia/pair_step_015000.pt` and `--benchmark movia` to `infer.py --evaluate`.

## 📚 Citation

```bibtex
@misc{liu2026physduolearningselfpairwise,
      title={PhysDuo: Learning Self and Pairwise Contact Dynamics for Compositional Multi-Object Simulation},
      author={Zhuoman Liu and Shufan Sun and Chen Wang and Yin Yang and Jiatao Gu and Lingjie Liu},
      year={2026},
      eprint={2612.16958},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.16958},
}
```
